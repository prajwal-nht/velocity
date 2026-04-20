from __future__ import annotations
import torch
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from dataclasses import dataclass
from transformers import (
    AutoProcessor, 
    AutoModelForZeroShotObjectDetection, 
    Sam2Model, 
    Sam2Processor
)
import cv2
import math

@dataclass
class BarDetection:
    box: np.ndarray  # [x1, y1, x2, y2]
    center: Tuple[float, float]
    score: float

class BarbellTracker:
    def __init__(
        self, 
        device: str = "cuda",
        gdino_id: str = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        sam_id: str = "facebook/sam2.1-hiera-tiny"
    ):
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        
        # Load Grounding DINO (Heavy Detector)
        self.processor = AutoProcessor.from_pretrained(gdino_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(self.device)
        
        # Load SAM 2 (Precision Segmenter)
        self.sam_processor = Sam2Processor.from_pretrained(sam_id)
        self.sam_model = Sam2Model.from_pretrained(sam_id).to(self.device)

        # Optimization State
        self.last_box: Optional[np.ndarray] = None
        self.frame_count = 0
        self.detect_every = 30 # Run heavy DINO every 30 frames

    def track_frame(self, frame_bgr: np.ndarray) -> Optional[BarDetection]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(frame_rgb)
        width, height = image_pil.size
        
        box = None
        score = 0.9 # Default high score for tracking
        
        # 1. Determine if we need to run the heavy Detector (DINO)
        if self.last_box is None or self.frame_count % self.detect_every == 0:
            inputs = self.processor(images=image_pil, text="barbell.", return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                target_sizes=[(height, width)],
                threshold=0.25,
                text_labels=[["barbell"]]
            )[0]

            if len(results["boxes"]) > 0:
                best_idx = torch.argmax(results["scores"]).item()
                box = results["boxes"][best_idx].cpu().numpy()
                score = results["scores"][best_idx].item()
            else:
                # If detector fails but we had a box, try to keep using it
                box = self.last_box
        else:
            # Use the box from the previous frame (FAST PATH)
            box = self.last_box

        if box is None:
            self.frame_count += 1
            return None

        # 2. Refine with SAM 2 (Every frame, but fast because search area is small)
        input_boxes = [[box.tolist()]] 
        inputs_sam = self.sam_processor(images=image_pil, input_boxes=input_boxes, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs_sam = self.sam_model(**inputs_sam)

        masks = self.sam_processor.post_process_masks(
            outputs_sam.pred_masks.cpu(),
            inputs_sam["original_sizes"].cpu(),
        )[0]
        
        best_mask = masks[0][torch.argmax(outputs_sam.iou_scores[0]).item()].numpy() > 0
        
        # 3. Calculate Center of Mass
        ys, xs = np.where(best_mask)
        if len(xs) < 20:
            # Fallback to box center
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        else:
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            center = pts.mean(axis=0) # [cx, cy]
            cx, cy = center[0], center[1]
            
            # Update last_box based on the NEW mask boundaries for the next frame
            padding = 10
            self.last_box = np.array([
                max(0, np.min(xs) - padding),
                max(0, np.min(ys) - padding),
                min(width-1, np.max(xs) + padding),
                min(height-1, np.max(ys) + padding)
            ])

        self.frame_count += 1
        return BarDetection(box=box, center=(float(cx), float(cy)), score=score)
