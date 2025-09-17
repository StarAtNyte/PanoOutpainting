# AI-Powered Panorama Outpainting Tool

This project contains an AI-powered tool specifically designed for converting cylindrical panoramas to VR-ready equirectangular format. Built with Python, FastAPI, and Modal Labs, this tool leverages state-of-the-art inpainting models to intelligently fill in missing areas of panoramic images, creating seamless 360-degree content suitable for VR applications.

![Cylindrical Input](cylindrical.png)
*Input: Original cylindrical panorama*

![Equirectangular Output](equirectangular.png)
*Output: VR-ready equirectangular panorama after AI outpainting*

## Features

### 1. VR Panorama Outpainter
- **panorama_outpainter.py**: Extends panoramic images to make them VR-ready by intelligently filling in the top, bottom, and side regions
- Uses FLUX.1-Fill-dev or SDXL Inpainting as fallback models
- Creates seamless cylindrical or equirectangular panoramas suitable for VR applications

### 2. Seamless Image 
- **seamless_api.py**: Converts any image into a seamless image
- Uses SDXL Refiner with specialized techniques to ensure edges connect perfectly
- Preserves maximum content while eliminating seams

## Prerequisites

- Python 3.11+
- Modal Labs account (for deployment)
- Hugging Face account with access tokens for model downloads
- GPU-enabled environment (recommended)

## Setup

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd PanoOutpainting
   ```

2. Install Modal CLI:
   ```bash
   pip install modal
   ```

3. Set up your Modal credentials:
   ```bash
   modal token new
   ```

4. Create a Modal secret for Hugging Face:
   ```bash
   modal secret create huggingface-secret HF_TOKEN=<your-huggingface-token>
   ```

## Usage

### Running the VR Panorama Outpainter

To start the panorama outpainter service:

```bash
modal serve panorama_outpainter.py
```

Once running, access the web interface at the provided Modal URL.

### Running the Seamless Texture Maker

To start the seamless texture service:

```bash
modal serve seamless_api.py
```

Once running, access the web interface at the provided Modal URL.

## API Endpoints

Both services provide the following endpoints:

- `GET /` - Web UI interface
- `GET /health` - Health check endpoint
- `POST /outpaint` (Panorama) or `POST /make-seamless` (Textures) - Processing endpoint

## How It Works

### VR Panorama Outpainter

1. Upload a panoramic image (cylindrical or equirectangular)
2. The system detects the panorama type and prepares it for outpainting
3. Using FLUX.1-Fill-dev or SDXL Inpainting, the system intelligently fills:
   - Top and bottom regions (ceiling/floor)
   - Left and right sides (for cylindrical continuity)
4. The result is a VR-ready panorama with seamless edges

### Seamless Image Maker

1. Upload any image
2. The system uses SDXL Refiner with specialized techniques:
   - Circular padding on convolutional layers
   - Horizontal noise rolling during early denoising steps
   - Minimal strength refinement to preserve content

## Models Used

- **FLUX.1-Fill-dev**: Primary model for panorama outpainting (`black-forest-labs/FLUX.1-Fill-dev`)
- **SDXL Inpainting**: Fallback model for panorama outpainting (`stabilityai/stable-diffusion-xl-base-1.0`)
- **SDXL Refiner**: Primary model for seamless texture creation (`stabilityai/stable-diffusion-xl-refiner-1.0`)

## Configuration

Both services can be configured through environment variables and request parameters:

### Panorama Outpainter Parameters
- `target_aspect_ratio`: Output aspect ratio (default: "2:1")
- `target_width`: Output width in pixels (default: 2048)
- `outpaint_prompt`: Description of content to generate (default: "seamless natural environment continuation")
- `guidance_scale`: Model guidance strength (default: 7.5)
- `num_inference_steps`: Number of denoising steps (default: 50)
- `seed`: Random seed for reproducible results (optional)

### Seamless Texture Parameters
- `strength`: How much to modify the original image (default: 0.15)
- `guidance_scale`: Model guidance strength (default: 7.5)
- `num_inference_steps`: Number of denoising steps (default: 20)
- `seed`: Random seed for reproducible results (optional)

