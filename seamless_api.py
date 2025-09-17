#!/usr/bin/env python3
"""
FastAPI for Seamless Image Generation and Refinement on Modal Labs.
Takes any image and makes it seamlessly tileable, with optional SDXL refinement.
"""
import torch
import modal
import os
import io
import base64
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from PIL import Image

app = modal.App("seamless-image-api")

# Base image with FastAPI and diffusion dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install([
        "libgl1-mesa-glx", 
        "libglib2.0-0"
    ])
    .pip_install([
        "torch==2.4.0",
        "torchvision==0.19.0", 
        "diffusers==0.30.3",
        "transformers==4.44.0",
        "accelerate==0.33.0",
        "Pillow",
        "safetensors",
        "xformers",
        "fastapi",
        "uvicorn",
        "python-multipart",
    ])
)

# Volume configuration
hf_cache_volume = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
CACHE_PATH = "/root/huggingface_cache"

# Global pipeline variables
refiner_pipeline = None

# Seamless generation functions
def asymmetricConv2DConvForward_circular(self, input, weight, bias):
    """Circular padding for Conv2d layers with proper LoRA support"""
    from torch.nn import functional as F
    from torch.nn.modules.utils import _pair
    
    self.paddingX = (
        self._reversed_padding_repeated_twice[0],
        self._reversed_padding_repeated_twice[1],
        0,
        0
    )
    self.paddingY = (
        0,
        0,
        self._reversed_padding_repeated_twice[2],
        self._reversed_padding_repeated_twice[3]
    )
    working = F.pad(input, self.paddingX, mode="circular")
    working = F.pad(working, self.paddingY, mode="circular")
    
    return F.conv2d(working, weight, bias, self.stride, _pair(0), self.dilation, self.groups)

def make_seamless(model):
    """Sets the padding mode to circular on Conv2d with LoRA compatibility"""
    import torch
    import torch.nn as nn
    from torch.nn import Conv2d
    import diffusers
    
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            # Handle LoRA compatibility
            if hasattr(diffusers.models, 'lora') and hasattr(diffusers.models.lora, 'LoRACompatibleConv'):
                if isinstance(module, diffusers.models.lora.LoRACompatibleConv) and module.lora_layer is None:
                    module.lora_layer = lambda *x: 0
            module._conv_forward = asymmetricConv2DConvForward_circular.__get__(module, Conv2d)

def disable_seamless(model):
    """Sets the padding mode back to default on Conv2d with LoRA compatibility"""
    import torch.nn as nn
    from torch.nn import Conv2d
    import diffusers
    
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            # Handle LoRA compatibility
            if hasattr(diffusers.models, 'lora') and hasattr(diffusers.models.lora, 'LoRACompatibleConv'):
                if isinstance(module, diffusers.models.lora.LoRACompatibleConv) and module.lora_layer is None:
                    module.lora_layer = lambda *x: 0
            module._conv_forward = nn.Conv2d._conv_forward.__get__(module, Conv2d)

def create_tiled_image(image, tile_size=4):
    """Create a tiled version of the image"""
    width, height = image.size
    tiled = Image.new('RGB', (width * tile_size, height * tile_size))
    
    for row in range(tile_size):
        for col in range(tile_size):
            x = col * width
            y = row * height
            tiled.paste(image, (x, y))
    
    return tiled



def refiner_seamless_callback(pipe, step_index, timestep, callback_kwargs):
    """
    Seamless callback for horizontal edges only.
    Sets UNet and VAE to have circular padding only on horizontal dimension.
    """
    import torch
    
    # Sets unet and VAE to have circular padding on conv2d for last 20% of steps (horizontal only)
    if step_index == int(pipe.num_timesteps * 0.8):
        print(f"    Applying horizontal seamless techniques at step {step_index} (80% mark)...")
        make_seamless(pipe.unet)
        make_seamless(pipe.vae)

    # Horizontal noise rolling only: shifts the noise horizontally and wraps around the edge  
    if step_index < int(pipe.num_timesteps * 0.8):
        callback_kwargs["latents"] = torch.roll(
            callback_kwargs["latents"], 
            shifts=(64, 0),  # Only horizontal rolling
            dims=(2, 3)
        )

    return callback_kwargs

# Enhanced negative prompt
DEFAULT_NEGATIVE_PROMPT = "blurry, soft focus, blur, soft, fuzzy, out of focus, unsharp, low resolution, low quality, poor quality, bad quality, lowres, pixelated, jpeg artifacts, compression artifacts, grainy, noisy, watermark, text, signature, logo, folds, creases, perspective, 3d effects, dimensional, shadows, lighting effects, depth, curved surface, bent material, folded, crumpled, seams, visible edges, discontinuity, mismatched patterns, asymmetric, uneven, irregular spacing, broken pattern"

# Pydantic models
class SeamlessRequest(BaseModel):
    image_data: str  # base64 encoded image
    strength: float = 0.15  # Very low strength for minimal changes
    guidance_scale: float = 7.5
    num_inference_steps: int = 20  # Fewer steps since we're just refining
    seed: Optional[int] = None

class SeamlessResponse(BaseModel):
    success: bool
    original_size: Dict[str, int]
    output_size: Dict[str, int]
    seamless_image: str  # base64 encoded
    processing_info: Dict[str, Any]

def load_refiner_pipeline():
    """Load SDXL refiner pipeline only."""
    global refiner_pipeline
    
    if refiner_pipeline is not None:
        return refiner_pipeline
    
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    
    print("Loading SDXL refiner pipeline...")
    
    refiner_model_id = "stabilityai/stable-diffusion-xl-refiner-1.0"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    
    # Load SDXL refiner pipeline directly
    refiner_pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        refiner_model_id,
        torch_dtype=torch.bfloat16,
        token=hf_token,
        use_safetensors=True,
        variant="fp16",
        cache_dir=CACHE_PATH
    ).to("cuda")
    
    # Enable memory optimizations
    refiner_pipeline.enable_attention_slicing()
    if hasattr(refiner_pipeline, 'enable_vae_slicing'):
        refiner_pipeline.enable_vae_slicing()
    
    print("SDXL refiner pipeline loaded successfully!")
    return refiner_pipeline

def get_optimal_dimensions(original_width, original_height, maintain_resolution=True):
    """Get optimal dimensions for SDXL processing"""
    if not maintain_resolution:
        # Use standard SDXL dimensions
        return 1024, 1024
    
    # Calculate aspect ratio
    aspect_ratio = original_width / original_height
    
    # SDXL works best with dimensions that are multiples of 8
    # and within certain size ranges
    max_pixels = 1024 * 1024  # 1MP limit for speed
    
    # Calculate new dimensions maintaining aspect ratio
    if aspect_ratio > 1:  # Landscape
        new_width = min(1024, int((max_pixels * aspect_ratio) ** 0.5))
        new_height = int(new_width / aspect_ratio)
    else:  # Portrait or square
        new_height = min(1024, int((max_pixels / aspect_ratio) ** 0.5))
        new_width = int(new_height * aspect_ratio)
    
    # Round to nearest multiple of 8
    new_width = ((new_width + 7) // 8) * 8
    new_height = ((new_height + 7) // 8) * 8
    
    # Ensure minimum size
    new_width = max(512, new_width)
    new_height = max(512, new_height)
    
    return new_width, new_height

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={CACHE_PATH: hf_cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
    memory=80000,
    keep_warm=0,
    container_idle_timeout=900, 
)
@modal.asgi_app()
def fastapi_app():
    """Create FastAPI app for seamless texture processing."""
    import torch
    from PIL import Image
    import os
    
    # Set environment
    os.environ["HF_HOME"] = CACHE_PATH
    
    # Initialize FastAPI app
    app = FastAPI(title="Seamless Image API", description="Make any image seamlessly tileable with AI refinement")
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # HTML template
    HTML_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Seamless Texture Maker</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 16px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #2c3e50, #3498db);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .main-content {
            padding: 40px;
        }
        
        .form-group {
            margin-bottom: 25px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #2c3e50;
        }
        
        input[type="file"], input[type="text"], input[type="number"], select, textarea {
            width: 100%;
            padding: 12px 16px;
            border: 2px solid #e1e8ed;
            border-radius: 8px;
            font-size: 16px;
        }
        
        input[type="file"] {
            border: 2px dashed #e1e8ed;
            background: #f8f9fa;
            cursor: pointer;
        }
        
        .settings-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }
        
        .generate-btn {
            background: linear-gradient(135deg, #3498db, #2980b9);
            color: white;
            border: none;
            padding: 16px 32px;
            border-radius: 8px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-top: 20px;
        }
        
        .generate-btn:hover {
            transform: translateY(-2px);
        }
        
        .generate-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        
        .preview-section {
            margin-top: 30px;
            text-align: center;
        }
        
        .image-preview {
            max-width: 100%;
            max-height: 400px;
            border-radius: 8px;
            margin: 20px 0;
            display: none;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            display: none;
        }
        
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .results {
            margin-top: 40px;
            display: none;
        }
        
        .comparison {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-top: 20px;
        }
        
        .image-card {
            background: #f8f9fa;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        }
        
        .image-card img {
            max-width: 100%;
            border-radius: 8px;
            margin-bottom: 10px;
        }
        
        .download-btn {
            background: #28a745;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 6px;
            cursor: pointer;
            margin: 5px;
            text-decoration: none;
            display: inline-block;
        }
        
        .error, .success {
            padding: 15px;
            border-radius: 8px;
            margin: 20px 0;
        }
        
        .error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        
        .success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Make Images</h1>
            <p>Make images seamless using SDXL Refiner only - minimal changes, maximum content preservation</p>
        </div>
        
        <div class="main-content">
            <form id="seamlessForm" enctype="multipart/form-data">
                <div class="form-group">
                    <label for="imageFile">📤 Upload Image:</label>
                    <input type="file" id="imageFile" name="imageFile" accept="image/*" required>
                    <img id="originalPreview" class="image-preview" alt="Original image preview">
                </div>
                
                
                <button type="submit" class="generate-btn" id="generateBtn">
                    🚀 Make Seamless with AI
                </button>
            </form>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Creating seamless image...</p>
                <p><small>This may take 1-3 minutes</small></p>
            </div>
            
            <div class="results" id="results">
                <h2>Results</h2>
                <div class="comparison" id="comparison">
                    <!-- Results will be shown here -->
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // Simple settings - no method toggle needed
        
        // Image preview
        document.getElementById('imageFile').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    const preview = document.getElementById('originalPreview');
                    preview.src = e.target.result;
                    preview.style.display = 'block';
                };
                reader.readAsDataURL(file);
            }
        });
        
        // Form submission
        document.getElementById('seamlessForm').onsubmit = async function(e) {
            e.preventDefault();
            
            const formData = new FormData();
            const fileInput = document.getElementById('imageFile');
            const file = fileInput.files[0];
            
            if (!file) {
                showMessage('Please select an image file', 'error');
                return;
            }
            
            // Show loading
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').style.display = 'none';
            document.getElementById('generateBtn').disabled = true;
            
            try {
                // Convert image to base64
                const reader = new FileReader();
                reader.onload = async function(e) {
                    const imageData = e.target.result.split(',')[1];
                    
                    const requestBody = {
                        image_data: imageData
                    };
                    
                    try {
                        const response = await fetch('/make-seamless', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json',
                            },
                            body: JSON.stringify(requestBody)
                        });
                        
                        const result = await response.json();
                        
                        if (result.success) {
                            displayResults(result);
                            showMessage('Successfully created seamless image!', 'success');
                        } else {
                            showMessage(`Error: ${result.error}`, 'error');
                        }
                        
                    } catch (error) {
                        showMessage(`Network error: ${error.message}`, 'error');
                    } finally {
                        document.getElementById('loading').style.display = 'none';
                        document.getElementById('generateBtn').disabled = false;
                    }
                };
                
                reader.readAsDataURL(file);
                
            } catch (error) {
                showMessage(`Error processing image: ${error.message}`, 'error');
                document.getElementById('loading').style.display = 'none';
                document.getElementById('generateBtn').disabled = false;
            }
        };
        
        function displayResults(result) {
            const comparison = document.getElementById('comparison');
            comparison.innerHTML = `
                <div class="image-card">
                    <h3>Original</h3>
                    <img src="${document.getElementById('originalPreview').src}" alt="Original">
                    <p>Size: ${result.original_size.width}×${result.original_size.height}</p>
                </div>
                <div class="image-card">
                    <h3>Seamless Image</h3>
                    <img src="data:image/png;base64,${result.seamless_image}" alt="Seamless">
                    <p>Size: ${result.output_size.width}×${result.output_size.height}</p>
                    <a href="data:image/png;base64,${result.seamless_image}" 
                       download="seamless_image.png" class="download-btn">
                        ⬇️ Download Seamless
                    </a>
                </div>
            `;
            
            document.getElementById('results').style.display = 'block';
            document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
        }
        
        function showMessage(message, type) {
            const messageDiv = document.createElement('div');
            messageDiv.className = type;
            messageDiv.textContent = message;
            document.querySelector('.main-content').appendChild(messageDiv);
            
            setTimeout(() => {
                messageDiv.remove();
            }, 5000);
        }
    </script>
</body>
</html>'''
    
    @app.get("/", response_class=HTMLResponse)
    async def serve_ui():
        """Serve the web UI."""
        return HTMLResponse(content=HTML_TEMPLATE)
    
    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy", "message": "Seamless Image API is running"}
    
    @app.post("/make-seamless", response_model=SeamlessResponse)
    async def make_seamless(request: SeamlessRequest):
        """Make an image seamless using only SDXL Refiner with direct image encoding."""
        try:
            print(f"Processing seamless request with SDXL Refiner only")
            
            # Decode input image
            image_data = base64.b64decode(request.image_data)
            original_image = Image.open(io.BytesIO(image_data)).convert("RGB")
            original_width, original_height = original_image.size
            
            print(f"Original image size: {original_width}x{original_height}")
            
            # Load refiner pipeline only
            refiner_pipe = load_refiner_pipeline()
            
            # Get optimal processing dimensions (maintain original aspect ratio)
            target_width, target_height = get_optimal_dimensions(
                original_width, original_height, maintain_resolution=True
            )
            
            print(f"Processing at: {target_width}x{target_height}")
            
            # Resize image for processing if needed
            if (target_width, target_height) != (original_width, original_height):
                processing_image = original_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
            else:
                processing_image = original_image
            
            # Set up seed
            if request.seed is not None:
                generator = torch.Generator(device="cuda").manual_seed(request.seed)
            else:
                generator = torch.Generator(device="cuda").manual_seed(torch.randint(0, 2**32 - 1, (1,)).item())
            
            # Minimal prompt focused only on edge enhancement
            edge_prompt = "seamless edges, smooth transitions, perfect tiling"
            
            print(f"Processing with minimal edge-focused prompt: {edge_prompt}")
            
            # Disable seamless initially (will be enabled during inference)
            disable_seamless(refiner_pipe.unet)
            disable_seamless(refiner_pipe.vae)
            
            # Use refiner directly on the input image with very low strength
            print("Using refiner only for minimal edge enhancement...")
            seamless_image = refiner_pipe(
                prompt=edge_prompt,
                negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                image=processing_image,
                strength=request.strength,  # Very low strength (0.15) for minimal changes
                num_inference_steps=request.num_inference_steps,  # Fewer steps (20)
                guidance_scale=request.guidance_scale,
                generator=generator,
                callback_on_step_end=refiner_seamless_callback
            ).images[0]
            
            # Resize back to original dimensions if needed
            if (target_width, target_height) != (original_width, original_height):
                seamless_image = seamless_image.resize((original_width, original_height), Image.Resampling.LANCZOS)
            
            # Convert result to base64
            output_buffer = io.BytesIO()
            seamless_image.save(output_buffer, format="PNG")
            seamless_b64 = base64.b64encode(output_buffer.getvalue()).decode()
            
            # Create processing info
            processing_info = {
                "method": "SDXL Refiner Only with Seamless Techniques",
                "original_resolution": f"{original_width}x{original_height}",
                "output_resolution": f"{seamless_image.width}x{seamless_image.height}",
                "strength": request.strength,
                "guidance_scale": request.guidance_scale,
                "num_inference_steps": request.num_inference_steps,
                "content_preservation": "Maximum (refiner only + very low strength)"
            }
            
            return SeamlessResponse(
                success=True,
                original_size={"width": original_width, "height": original_height},
                output_size={"width": seamless_image.width, "height": seamless_image.height},
                seamless_image=seamless_b64,
                processing_info=processing_info
            )
            
        except Exception as e:
            print(f"Error during seamless processing: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
    
    return app

@app.local_entrypoint()
def serve():
    """Start the seamless image API server."""
    print("Starting Seamless Image API...")
    print("API will be available at the Modal endpoint URL")
    print("\nEndpoints:")
    print("  GET  / - Web UI")
    print("  GET  /health - Health check")
    print("  POST /make-seamless - Make image seamless")

if __name__ == "__main__":
    print("Seamless Image API for Modal Labs")
    print("Usage: modal serve seamless_api.py")