#!/usr/bin/env python3
"""
FastAPI VR Panorama Outpainter for Modal Labs
Outpaints cylindrical panorama polar regions using FLUX for VR-ready images
"""
import modal
import io
import base64
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from PIL import Image, ImageOps

app = modal.App("panorama-outpainter")

# Base image with FastAPI and diffusion dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install([
        "libgl1-mesa-glx", 
        "libglib2.0-0",
        "libgomp1"
    ])
    .pip_install([
        "torch>=2.4.0",
        "torchvision>=0.19.0", 
        "diffusers>=0.31.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "Pillow",
        "opencv-python",
        "numpy",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "sentencepiece",
        "xformers",
    ])
)

# Volume configuration
hf_cache_volume = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
CACHE_PATH = "/root/huggingface_cache"

# Global pipeline variables
flux_pipeline = None

# Pydantic models
class OutpaintRequest(BaseModel):
    image_data: str  # base64 encoded image
    target_aspect_ratio: str = "2:1"  # VR standard
    target_width: int = 2048
    target_height: int = 1024
    outpaint_prompt: str = "seamless natural environment continuation"
    guidance_scale: float = 7.5
    num_inference_steps: int = 50
    seed: Optional[int] = None

class OutpaintResponse(BaseModel):
    success: bool
    original_size: Dict[str, int]
    output_size: Dict[str, int]
    outpainted_image: str  # base64 encoded
    processing_info: Dict[str, Any]

def load_flux_pipeline():
    """Load FLUX.1-Fill-dev pipeline for outpainting."""
    global flux_pipeline
    
    if flux_pipeline is not None:
        return flux_pipeline
    
    import torch
    import os
    
    print("Loading outpainting pipeline...")
    
    # Disable torch optimizations that cause issues with FLUX
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    try:
        # Try to import FluxFillPipeline (newer diffusers versions)
        from diffusers import FluxFillPipeline
        
        print("Attempting to load FLUX.1-Fill-dev...")
        flux_pipeline = FluxFillPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-Fill-dev",
            torch_dtype=torch.bfloat16,
            cache_dir=CACHE_PATH,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else None
        ).to("cuda")
        print("FLUX.1-Fill-dev loaded successfully!")
        
    except Exception as e:
        # Fallback to SDXL inpainting if FLUX fails for any reason
        print(f"FLUX loading failed ({e}), using SDXL inpainting as fallback...")
        from diffusers import StableDiffusionXLInpaintPipeline
        
        # Use SDXL inpainting as reliable fallback
        flux_pipeline = StableDiffusionXLInpaintPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.bfloat16,
            cache_dir=CACHE_PATH,
            use_safetensors=True,
            variant="fp16"
        ).to("cuda")
        print("SDXL inpainting pipeline loaded successfully!")
    
    # Enable memory optimizations
    try:
        flux_pipeline.enable_attention_slicing()
        if hasattr(flux_pipeline, 'enable_vae_slicing'):
            flux_pipeline.enable_vae_slicing()
    except Exception as e:
        print(f"Warning: Could not enable memory optimizations: {e}")
    
    return flux_pipeline

def detect_panorama_type(image):
    """Detect if image is cylindrical or equirectangular panorama."""
    width, height = image.size
    aspect_ratio = width / height
    
    if 1.8 <= aspect_ratio <= 2.2:
        return "equirectangular", aspect_ratio
    elif 2.5 <= aspect_ratio <= 4.0:
        return "cylindrical", aspect_ratio
    else:
        return "unknown", aspect_ratio

def create_polar_mask(width, height, polar_region_height=0.15):
    """Create mask for polar regions that need outpainting."""
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Top polar region (North pole)
    top_region = int(height * polar_region_height)
    mask[:top_region, :] = 255
    
    # Bottom polar region (South pole) 
    bottom_region = int(height * polar_region_height)
    mask[-bottom_region:, :] = 255
    
    return Image.fromarray(mask)

def create_side_mask(width, height, side_region_width=0.1):
    """Create mask for side regions that need outpainting for cylindrical connection."""
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Left side region
    left_region = int(width * side_region_width)
    mask[:, :left_region] = 255
    
    # Right side region
    right_region = int(width * side_region_width)
    mask[:, -right_region:] = 255
    
    return Image.fromarray(mask)

def crop_panorama_sides(image, crop_percentage=0.05):
    """Crop a small amount from left and right sides to remove edge artifacts."""
    width, height = image.size
    crop_width = int(width * crop_percentage)
    
    # Crop from both sides
    cropped = image.crop((crop_width, 0, width - crop_width, height))
    
    return cropped

def resize_for_outpainting(image, target_width, target_height):
    """Resize image while maintaining aspect ratio and preparing for outpainting."""
    original_width, original_height = image.size
    
    # Calculate scaling to fit within target dimensions
    scale_w = target_width / original_width
    scale_h = target_height / original_height
    scale = min(scale_w, scale_h)
    
    # Resize image
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Create canvas with target dimensions
    canvas = Image.new('RGB', (target_width, target_height), (0, 0, 0))
    
    # Center the resized image on canvas
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas.paste(resized_image, (offset_x, offset_y))
    
    # Create mask for areas that need outpainting
    mask = Image.new('L', (target_width, target_height), 255)  # White = outpaint
    mask_region = Image.new('L', (new_width, new_height), 0)   # Black = keep original
    mask.paste(mask_region, (offset_x, offset_y))
    
    return canvas, mask, (offset_x, offset_y, new_width, new_height)

def resize_for_side_outpainting(image, target_width, target_height, side_extension_width=0.2):
    """Resize image for cylindrical side outpainting where left and right sides will connect."""
    original_width, original_height = image.size
    
    # Calculate the core content width (leaving space for side extensions)
    core_width = int(target_width * (1 - side_extension_width))
    
    # Scale to fit height and core width
    scale_h = target_height / original_height
    scale_w = core_width / original_width
    scale = min(scale_h, scale_w)
    
    # Resize image
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Create canvas with target dimensions
    canvas = Image.new('RGB', (target_width, target_height), (0, 0, 0))
    
    # Center the resized image on canvas
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas.paste(resized_image, (offset_x, offset_y))
    
    # Create mask for side areas that need outpainting
    mask = Image.new('L', (target_width, target_height), 0)  # Black = keep
    
    # Mark left and right side areas for outpainting
    extension_width = int(target_width * side_extension_width / 2)
    mask_array = np.array(mask)
    mask_array[:, :extension_width] = 255  # Left side
    mask_array[:, -extension_width:] = 255  # Right side
    mask = Image.fromarray(mask_array)
    
    return canvas, mask, (offset_x, offset_y, new_width, new_height)

def enhance_polar_regions(image, mask, prompt, pipeline, guidance_scale=7.5, num_inference_steps=50, seed=None):
    """Use FLUX to outpaint polar regions of panorama."""
    import torch
    
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
    else:
        generator = None
    
    # Enhanced prompt for interior panoramic continuity
    enhanced_prompt = f"{prompt}, seamless interior panoramic environment, consistent room architecture, matching ceiling and floor, uniform lighting, high quality, detailed architectural continuation"
    
    print(f"Outpainting with prompt: {enhanced_prompt}")
    
    # Check pipeline type and use appropriate parameters
    pipeline_name = pipeline.__class__.__name__
    print(f"Using pipeline: {pipeline_name}")
    
    try:
        if "FluxFill" in pipeline_name:
            # FluxFillPipeline parameters - try with reduced parameters first
            try:
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                    height=image.height,
                    width=image.width,
                    max_sequence_length=512
                ).images[0]
            except Exception as flux_error:
                print(f"FLUX with full parameters failed: {flux_error}")
                # Try with minimal parameters
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps
                ).images[0]
        elif "SDXL" in pipeline_name or "StableDiffusion" in pipeline_name:
            # SDXL inpainting parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator,
                height=image.height,
                width=image.width
            ).images[0]
        else:
            # Generic pipeline with minimal parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator
            ).images[0]
            
    except Exception as e:
        print(f"All pipeline attempts failed: {e}")
        print(f"Error type: {type(e).__name__}")
        # Final fallback - return original image with simple processing
        print("Using OpenCV inpainting fallback...")
        return simple_outpaint_fallback(image, mask)
    
    return result

def enhance_side_regions(image, mask, prompt, pipeline, guidance_scale=7.5, num_inference_steps=50, seed=None):
    """Use FLUX to outpaint side regions for cylindrical panorama connection."""
    import torch
    
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
    else:
        generator = None
    
    # Enhanced prompt for cylindrical continuity
    enhanced_prompt = f"{prompt}, seamless cylindrical panoramic continuation, consistent horizontal environment, matching architectural elements left and right, continuous wall textures, uniform lighting, high quality, detailed environmental continuation"
    
    print(f"Outpainting sides with prompt: {enhanced_prompt}")
    
    # Check pipeline type and use appropriate parameters
    pipeline_name = pipeline.__class__.__name__
    print(f"Using pipeline: {pipeline_name}")
    
    try:
        if "FluxFill" in pipeline_name:
            # FluxFillPipeline parameters - try with reduced parameters first
            try:
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                    height=image.height,
                    width=image.width,
                    max_sequence_length=512
                ).images[0]
            except Exception as flux_error:
                print(f"FLUX with full parameters failed: {flux_error}")
                # Try with minimal parameters
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps
                ).images[0]
        elif "SDXL" in pipeline_name or "StableDiffusion" in pipeline_name:
            # SDXL inpainting parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator,
                height=image.height,
                width=image.width
            ).images[0]
        else:
            # Generic pipeline with minimal parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator
            ).images[0]
            
    except Exception as e:
        print(f"All pipeline attempts failed: {e}")
        print(f"Error type: {type(e).__name__}")
        # Final fallback - return original image with simple processing
        print("Using OpenCV inpainting fallback...")
        return simple_outpaint_fallback(image, mask)
    
    return result

def create_combined_mask(width, height, side_region_width=0.1, polar_region_height=0.15):
    """Create mask for both side and polar regions that need outpainting."""
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Side regions for cylindrical connection
    left_region = int(width * side_region_width)
    right_region = int(width * side_region_width)
    mask[:, :left_region] = 255  # Left side
    mask[:, -right_region:] = 255  # Right side
    
    # Polar regions for vertical extension
    top_region = int(height * polar_region_height)
    bottom_region = int(height * polar_region_height)
    mask[:top_region, :] = 255  # Top polar region
    mask[-bottom_region:, :] = 255  # Bottom polar region
    
    return Image.fromarray(mask)

def resize_for_combined_outpainting(image, target_width, target_height, side_extension_width=0.15, vertical_extension_height=0.25):
    """Resize image for combined horizontal and vertical outpainting."""
    original_width, original_height = image.size
    
    # For better results, scale the image to take up most of the canvas
    # leaving smaller margins for outpainting
    scale_w = target_width / original_width * 0.85  # Leave 15% for sides
    scale_h = target_height / original_height * 0.75  # Leave 25% for top/bottom
    scale = min(scale_w, scale_h)
    
    # Resize image
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    print(f"Resized image: {original_width}x{original_height} -> {new_width}x{new_height}")
    
    # Create canvas with target dimensions
    canvas = Image.new('RGB', (target_width, target_height), (0, 0, 0))
    
    # Center the resized image on canvas
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas.paste(resized_image, (offset_x, offset_y))
    
    print(f"Image placed at offset: ({offset_x}, {offset_y})")
    
    # Create mask for areas that need outpainting
    mask = Image.new('L', (target_width, target_height), 255)  # White = outpaint everything
    
    # Mark the area where the original image is placed as "keep" (black)
    mask_region = Image.new('L', (new_width, new_height), 0)   # Black = keep original
    mask.paste(mask_region, (offset_x, offset_y))
    
    print(f"Mask created: {mask.size}, outpaint regions around {new_width}x{new_height} content")
    
    return canvas, mask, (offset_x, offset_y, new_width, new_height)

def enhance_combined_regions(image, mask, prompt, pipeline, guidance_scale=7.5, num_inference_steps=50, seed=None):
    """Use FLUX to outpaint both horizontal and vertical regions."""
    import torch
    
    if seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
    else:
        generator = None
    
    # Enhanced prompt for combined outpainting
    enhanced_prompt = f"{prompt}, seamless panoramic environment continuation, consistent architectural elements horizontally and vertically, continuous ceiling above and floor below, matching wall textures on sides, uniform lighting throughout, high quality, detailed environmental continuation"
    
    print(f"Combined outpainting with prompt: {enhanced_prompt}")
    
    # Check pipeline type and use appropriate parameters
    pipeline_name = pipeline.__class__.__name__
    print(f"Using pipeline: {pipeline_name}")
    
    try:
        if "FluxFill" in pipeline_name:
            # FluxFillPipeline parameters - try with reduced parameters first
            try:
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                    height=image.height,
                    width=image.width,
                    max_sequence_length=512
                ).images[0]
            except Exception as flux_error:
                print(f"FLUX with full parameters failed: {flux_error}")
                # Try with minimal parameters
                result = pipeline(
                    prompt=enhanced_prompt,
                    image=image,
                    mask_image=mask,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps
                ).images[0]
        elif "SDXL" in pipeline_name or "StableDiffusion" in pipeline_name:
            # SDXL inpainting parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator,
                height=image.height,
                width=image.width
            ).images[0]
        else:
            # Generic pipeline with minimal parameters
            result = pipeline(
                prompt=enhanced_prompt,
                image=image,
                mask_image=mask,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator
            ).images[0]
            
    except Exception as e:
        print(f"All pipeline attempts failed: {e}")
        print(f"Error type: {type(e).__name__}")
        # Final fallback - return original image with simple processing
        print("Using OpenCV inpainting fallback...")
        return simple_outpaint_fallback(image, mask)
    
    return result

def simple_outpaint_fallback(image, mask):
    """Simple fallback outpainting using image processing."""
    import cv2
    import numpy as np
    from PIL import Image
    
    # Convert PIL to OpenCV
    img_array = np.array(image)
    mask_array = np.array(mask)
    
    # Use OpenCV inpainting as fallback
    result_array = cv2.inpaint(img_array, mask_array, 3, cv2.INPAINT_TELEA)
    
    # Convert back to PIL
    return Image.fromarray(result_array)

def convert_to_vr_ready(image, target_aspect_ratio="2:1"):
    """Final processing to ensure VR compatibility."""
    width, height = image.size
    target_ratio = eval(target_aspect_ratio.replace(":", "/"))
    
    if width / height != target_ratio:
        # Crop or pad to exact VR aspect ratio
        if width / height > target_ratio:
            # Too wide, crop width
            new_width = int(height * target_ratio)
            left = (width - new_width) // 2
            image = image.crop((left, 0, left + new_width, height))
        else:
            # Too narrow, pad width
            new_width = int(height * target_ratio)
            canvas = Image.new('RGB', (new_width, height), (0, 0, 0))
            left = (new_width - width) // 2
            canvas.paste(image, (left, 0))
            image = canvas
    
    return image

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={CACHE_PATH: hf_cache_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
    memory=80000,
    keep_warm=0,
    container_idle_timeout=900,  # 15 minutes (900 seconds)
)
@modal.asgi_app()
def fastapi_app():
    """Create FastAPI app for panorama outpainting."""
    import torch
    from PIL import Image
    import os
    
    # Set environment
    os.environ["HF_HOME"] = CACHE_PATH
    
    # Initialize FastAPI app
    app = FastAPI(title="VR Panorama Outpainter", description="Outpaint panoramas for VR using FLUX")
    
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
    <title>VR Panorama Outpainter</title>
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
        }
        
        .download-btn {
            background: #28a745;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 6px;
            cursor: pointer;
            margin: 10px 5px;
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
            <h1>🌐 VR Panorama Outpainter</h1>
            <p>Transform your panoramic images into VR-ready content using AI outpainting</p>
        </div>
        
        <div class="main-content">
            <form id="outpaintForm" enctype="multipart/form-data">
                <div class="form-group">
                    <label for="imageFile">📤 Upload Panoramic Image:</label>
                    <input type="file" id="imageFile" name="imageFile" accept="image/*" required>
                    <img id="originalPreview" class="image-preview" alt="Original image preview">
                </div>
                
                <div class="form-group">
                    <label for="outpaintPrompt">✨ Outpainting Description:</label>
                    <select id="promptPresets" onchange="updatePrompt()">
                        <option value="">Choose a preset or write custom...</option>
                        <option value="seamless interior room continuation, white ceiling with recessed lighting above, hardwood floor below, continuous walls on sides">Office/Conference Room</option>
                        <option value="seamless interior room continuation, decorative ceiling with chandeliers above, marble floor below, ornate walls continuing horizontally">Luxury Interior</option>
                        <option value="seamless interior room continuation, modern ceiling with track lighting above, polished concrete floor below, clean wall surfaces extending sides">Modern Space</option>
                        <option value="seamless interior room continuation, traditional ceiling with crown molding above, carpet floor below, classic wall patterns on sides">Traditional Room</option>
                        <option value="seamless interior room continuation, industrial ceiling with exposed beams above, wooden floor below, brick or concrete walls extending horizontally">Industrial/Loft</option>
                    </select>
                    <textarea id="outpaintPrompt" name="outpaintPrompt" rows="3" 
                        placeholder="Describe what should be in the extended areas (e.g., 'ceiling with lighting above, floor with carpet below, walls continuing on sides')">seamless interior room continuation, ceiling with lighting fixtures above, floor with matching flooring below, continuous walls extending on left and right sides</textarea>
                </div>
                
                <div class="settings-grid">
                    <div class="form-group">
                        <label for="targetWidth">🖼️ Target Width:</label>
                        <select id="targetWidth" name="targetWidth">
                            <option value="1920">1920px (HD)</option>
                            <option value="2048" selected>2048px (2K)</option>
                            <option value="4096">4096px (4K)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="aspectRatio">📐 Aspect Ratio:</label>
                        <select id="aspectRatio" name="aspectRatio">
                            <option value="2:1" selected>2:1 (VR Standard)</option>
                            <option value="16:9">16:9 (Widescreen)</option>
                            <option value="21:9">21:9 (Ultra-wide)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="guidanceScale">🎯 Guidance Scale:</label>
                        <select id="guidanceScale" name="guidanceScale">
                            <option value="5.0">5.0 (More creative)</option>
                            <option value="7.5" selected>7.5 (Balanced)</option>
                            <option value="10.0">10.0 (More precise)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="steps">⚡ Inference Steps:</label>
                        <select id="steps" name="steps">
                            <option value="30">30 (Faster)</option>
                            <option value="50" selected>50 (Balanced)</option>
                            <option value="75">75 (Higher quality)</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="seed">🎲 Seed (Optional):</label>
                        <input type="number" id="seed" name="seed" placeholder="Random if empty">
                    </div>
                </div>
                
                <button type="submit" class="generate-btn" id="generateBtn">
                    🚀 Generate VR-Ready Panorama
                </button>
            </form>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Processing your panorama...</p>
                <p><small>This may take 2-5 minutes depending on size</small></p>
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
        
        // Prompt preset handler
        function updatePrompt() {
            const presetSelect = document.getElementById('promptPresets');
            const promptTextarea = document.getElementById('outpaintPrompt');
            
            if (presetSelect.value) {
                promptTextarea.value = presetSelect.value;
            }
        }
        
        // Form submission
        document.getElementById('outpaintForm').onsubmit = async function(e) {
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
                    
                    const targetWidth = parseInt(document.getElementById('targetWidth').value);
                    const aspectRatio = document.getElementById('aspectRatio').value;
                    const targetHeight = Math.round(targetWidth / eval(aspectRatio.replace(':', '/')));
                    
                    const requestBody = {
                        image_data: imageData,
                        target_aspect_ratio: aspectRatio,
                        target_width: targetWidth,
                        target_height: targetHeight,
                        outpaint_prompt: document.getElementById('outpaintPrompt').value,
                        guidance_scale: parseFloat(document.getElementById('guidanceScale').value),
                        num_inference_steps: parseInt(document.getElementById('steps').value)
                    };
                    
                    const seedValue = document.getElementById('seed').value;
                    if (seedValue) {
                        requestBody.seed = parseInt(seedValue);
                    }
                    
                    try {
                        const response = await fetch('/outpaint', {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json',
                            },
                            body: JSON.stringify(requestBody)
                        });
                        
                        const result = await response.json();
                        
                        if (result.success) {
                            displayResults(result);
                            showMessage('Successfully generated VR-ready panorama!', 'success');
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
                    <h3>VR-Ready Outpainted</h3>
                    <img src="data:image/png;base64,${result.outpainted_image}" alt="Outpainted">
                    <p>Size: ${result.output_size.width}×${result.output_size.height}</p>
                    <a href="data:image/png;base64,${result.outpainted_image}" 
                       download="vr_panorama_outpainted.png" class="download-btn">
                        ⬇️ Download VR Panorama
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
        return {"status": "healthy", "message": "VR Panorama Outpainter is running"}
    
    @app.post("/outpaint", response_model=OutpaintResponse)
    async def outpaint_panorama(request: OutpaintRequest):
        """Outpaint panoramic image for VR readiness."""
        try:
            print(f"Processing outpaint request: {request.target_width}x{request.target_height}")
            
            # Load pipeline
            pipeline = load_flux_pipeline()
            
            # Decode input image
            image_data = base64.b64decode(request.image_data)
            original_image = Image.open(io.BytesIO(image_data)).convert("RGB")
            original_width, original_height = original_image.size
            
            print(f"Original image size: {original_width}x{original_height}")
            
            # Detect panorama type
            pano_type, aspect_ratio = detect_panorama_type(original_image)
            print(f"Detected panorama type: {pano_type} (aspect ratio: {aspect_ratio:.2f})")
            
            # First crop the sides slightly to remove edge artifacts
            cropped_image = crop_panorama_sides(original_image, crop_percentage=0.02)
            
            # Resize and prepare for combined outpainting (horizontal sides + vertical)
            canvas, mask, crop_info = resize_for_combined_outpainting(
                cropped_image, request.target_width, request.target_height,
                side_extension_width=0.15, vertical_extension_height=0.25
            )
            
            print(f"Canvas size: {canvas.size}, Mask size: {mask.size}")
            
            # Perform combined outpainting (horizontal + vertical)
            outpainted_image = enhance_combined_regions(
                canvas, mask, request.outpaint_prompt, pipeline,
                guidance_scale=request.guidance_scale,
                num_inference_steps=request.num_inference_steps,
                seed=request.seed
            )
            
            # Convert to VR-ready format
            vr_ready_image = convert_to_vr_ready(outpainted_image, request.target_aspect_ratio)
            
            # Convert result to base64
            output_buffer = io.BytesIO()
            vr_ready_image.save(output_buffer, format="PNG")
            output_b64 = base64.b64encode(output_buffer.getvalue()).decode()
            
            return OutpaintResponse(
                success=True,
                original_size={"width": original_width, "height": original_height},
                output_size={"width": vr_ready_image.width, "height": vr_ready_image.height},
                outpainted_image=output_b64,
                processing_info={
                    "panorama_type": pano_type,
                    "original_aspect_ratio": aspect_ratio,
                    "target_aspect_ratio": request.target_aspect_ratio,
                    "outpaint_prompt": request.outpaint_prompt
                }
            )
            
        except Exception as e:
            print(f"Error during outpainting: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
    
    return app

@app.local_entrypoint()
def serve():
    """Start the panorama outpainter server."""
    print("Starting VR Panorama Outpainter...")
    print("API will be available at the Modal endpoint URL")
    print("\nEndpoints:")
    print("  GET  / - Web UI")
    print("  GET  /health - Health check")
    print("  POST /outpaint - Outpaint panoramic image")

if __name__ == "__main__":
    print("VR Panorama Outpainter for Modal Labs")
    print("Usage: modal serve panorama_outpainter.py")