import os
import cv2
import numpy as np
from vlm.coco_classes import COCO_CLASSES
from vlm.detector.yolov7 import YOLOv7Client
from vlm.segmentor.sam import MobileSAMClient
from vlm.detector.grounding_dino import GroundingDINOClient
from vlm.itm.blip2itm import BLIP2ITMClient
from vlm.utils.get_itm_message import get_itm_message

yolov7_detector = YOLOv7Client(port=int(os.environ.get("YOLO_DETECTOR_PORT", "12184")))
blip2_itm = BLIP2ITMClient(port=int(os.environ.get("BLIP2_ITM_PORT", "12182")))
sam_segmentor = MobileSAMClient(port=int(os.environ.get("MOBILE_SAM_PORT", "12183")))
dino_detector = GroundingDINOClient(port=int(os.environ.get("GROUNDING_DINO_PORT", "12181")))


def get_segmentation(segmented_img, idx, detections, img, label, score, color):
    object_mask = np.zeros((480, 640), dtype=np.uint8)
    bbox_denorm = detections.boxes[idx] * np.array(
        [img.shape[1], img.shape[0], img.shape[1], img.shape[0]]
    )
    x1, y1, x2, y2 = [int(v) for v in bbox_denorm]
    bbox_area = (x2 - x1) * (y2 - y1)
    img_area = img.shape[0] * img.shape[1]

    if bbox_area / img_area < 0.99:
        object_mask = sam_segmentor.segment_bbox(img, bbox_denorm.tolist())
        contours, _ = cv2.findContours(
            object_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            cv2.drawContours(segmented_img, [contour], 0, color, 4)

        cv2.rectangle(
            segmented_img,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        label_text = f"{label} ({score:.2f})"
        (text_width, text_height), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2
        )
        label_x = x1
        label_y = y1 - text_height
        cv2.rectangle(
            segmented_img,
            (label_x, label_y - 30),
            (label_x + text_width, label_y + text_height),
            color,
            2,
        )
        cv2.putText(
            segmented_img,
            label_text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            (255, 255, 255),
            1,
        )

    return segmented_img, object_mask

def get_object(right_label, img, cfg, similar_answer):
    score_list = []
    object_masks_list = []
    segmented_img = img.copy()
    label_list = []
    coco_label = []
    dino_label = []
    right_label_list = list(map(str.strip, right_label.split('|')))
    precision_sensitive_targets = {
        "picture",
        "framed photograph",
        "table",
        "dining table",
        "coffee table",
        "desk",
    }
    target_aliases = {
        "tv": ["television", "tv monitor", "monitor"],
        # "wc"/"commode" are too permissive in scene text grounding and
        # often latch onto generic furniture or bathroom fixtures.
        "toilet": ["toilet bowl"],
        "chair": ["armchair", "office chair", "desk chair", "dining chair", "seat"],
        "seating": ["chair", "armchair", "couch", "sofa", "bench", "stool", "seat"],
        "picture": ["framed photograph", "wall picture", "wall art", "photo frame"],
        "framed photograph": ["picture", "wall picture", "photo frame"],
        "pillow": ["cushion"],
    }
    expanded_target_labels = list(right_label_list)
    for label in right_label_list:
        for alias in target_aliases.get(label, []):
            if alias not in expanded_target_labels:
                expanded_target_labels.append(alias)
    canonical_target_set = set(right_label_list)
    target_label_set = set(expanded_target_labels)
    target_alias_set = target_label_set - canonical_target_set
    has_coco_target = any(label in COCO_CLASSES for label in right_label_list)
    precision_sensitive_target = any(label in precision_sensitive_targets for label in right_label_list)

    def target_precision_floor(label_detected, source):
        if label_detected in {"picture", "framed photograph"}:
            return 0.34 if source == "dino" else 0.30
        if label_detected in {"table", "dining table", "coffee table", "desk"}:
            return 0.30 if source == "dino" else 0.26
        return 0.0

    def is_target_match(label_detected, score, source):
        if label_detected in canonical_target_set:
            return score >= max(
                target_precision_floor(label_detected, source),
                0.0 if not precision_sensitive_target else cfg.yolo.confidence_threshold_yolo
                if source == "yolo"
                else cfg.groundingDINO.confidence_threshold_dino,
            )
        if label_detected not in target_alias_set:
            return False
        # For targets that YOLO already supports, keep DINO fallback strict and
        # only accept aliases when they are unusually confident.
        if has_coco_target:
            return source == "yolo" and score >= max(
                cfg.yolo.confidence_threshold_yolo + 0.10, 0.45
            )
        return score >= max(
            cfg.groundingDINO.confidence_threshold_dino + 0.12,
            0.40,
            target_precision_floor(label_detected, source),
        )

    all_answer = list(expanded_target_labels)
    if not precision_sensitive_target:
        all_answer.extend(similar_answer)
    for label in all_answer:
        if label in COCO_CLASSES:
            coco_label.append(label)
        else:
            dino_label.append(label)

    if (not has_coco_target) and any(item in dino_label for item in expanded_target_labels):
        dino_label = all_answer
        coco_label = []
        for label in expanded_target_labels:
            if label in COCO_CLASSES:
                coco_label.append(label)

    detected_boxes = []

    if has_coco_target:
        # For native COCO targets, avoid mixing in open-vocabulary prompts from
        # the similarity list. This keeps the target channel driven by the
        # stronger closed-set detector and prevents slow/unstable OV fallback.
        dino_label = []

    if coco_label:
        target_coco_labels = [label for label in right_label_list if label in COCO_CLASSES]
        seen_target_boxes = []

        if target_coco_labels:
            target_conf = min(cfg.yolo.confidence_threshold_yolo, 0.18)
            if precision_sensitive_target:
                target_conf = max(
                    cfg.yolo.confidence_threshold_yolo,
                    max(target_precision_floor(label, "yolo") for label in target_coco_labels),
                )
            target_detections = yolov7_detector.predict(
                img,
                classes=target_coco_labels,
                agnostic_nms=cfg.yolo.agnostic_nms,
                conf_thres=target_conf,
                iou_thres=cfg.yolo.iou_threshold_yolo,
            )
            for idx in range(len(target_detections.logits)):
                label_detected = target_detections.phrases[idx]
                score = target_detections.logits[idx].item()
                if not is_target_match(label_detected, score, "yolo"):
                    continue
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, target_detections, img, label_detected, score, color=(255, 0, 0)
                )
                score_list.append(score)
                object_masks_list.append(object_mask)
                label_list.append(0)
                detected_boxes.append(target_detections.boxes[idx])
                seen_target_boxes.append(target_detections.boxes[idx])

        detections = yolov7_detector.predict(
            img,
            classes=coco_label,
            agnostic_nms=cfg.yolo.agnostic_nms,
            conf_thres=cfg.yolo.confidence_threshold_yolo,
            iou_thres=cfg.yolo.iou_threshold_yolo,
        )
        for idx in range(len(detections.logits)):
            label_detected = detections.phrases[idx]
            score = detections.logits[idx].item()
            is_duplicate = False
            for existing_box in detected_boxes:
                iou = compute_box_iou(detections.boxes[idx], existing_box)
                if iou > 0.5:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            if is_target_match(label_detected, score, "yolo"):
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                )
                score_list.append(score)
                object_masks_list.append(object_mask)
                label_list.append(0)
                detected_boxes.append(detections.boxes[idx])
            elif detections.phrases[idx] in coco_label:
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(0, 255, 0)
                )
                score_list.append(score)
                object_masks_list.append(object_mask)
                label_list.append(list(all_answer).index(label_detected) - len(right_label_list)+1)

    target_found_by_yolo = any(l == 0 for l in label_list)
    
    use_dino_for_target = (not target_found_by_yolo)
    
    if dino_label or use_dino_for_target:
        if use_dino_for_target:
            # For COCO targets we use DINO only as a strict fallback, so avoid
            # broad aliases that generate spurious target hits.
            caption = ' '.join(f'{item}.  ' for item in right_label_list)
        else:
            caption = ' '.join(f'{item}.  ' for item in dino_label)
        dino_box_threshold = cfg.groundingDINO.confidence_threshold_dino
        if precision_sensitive_target:
            dino_box_threshold = max(
                dino_box_threshold,
                max(target_precision_floor(label, "dino") for label in right_label_list),
            )
        
        try:
            detections = dino_detector.predict(img, caption=caption, 
                                            box_threshold=dino_box_threshold, 
                                            text_threshold=cfg.groundingDINO.text_threshold)
            for idx in range(len(detections.logits)):
                label_detected = detections.phrases[idx]
                score = detections.logits[idx].item()
                
                is_duplicate = False
                for existing_box in detected_boxes:
                    iou = compute_box_iou(detections.boxes[idx], existing_box)
                    if iou > 0.5:
                        is_duplicate = True
                        break
                if is_duplicate:
                    continue
                    
                if is_target_match(label_detected, score, "dino"):
                    segmented_img, object_mask = get_segmentation(
                        segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                    )
                    score_list.append(score)
                    object_masks_list.append(object_mask)
                    label_list.append(0)

                elif label_detected in dino_label:
                    segmented_img, object_mask = get_segmentation(
                        segmented_img, idx, detections, img, label_detected, score, color=(0, 255, 0)
                    )
                    score_list.append(score)
                    object_masks_list.append(object_mask)
                    label_list.append(list(all_answer).index(label_detected) - len(right_label_list)+1)
        except Exception as e:
            print(f"GroundingDINO detection failed: {e}")

    return segmented_img, score_list, object_masks_list, label_list


def compute_box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def get_object_with_itm(label, img, cfg):
    score_list = []
    object_masks_list = []
    cosine_list = []
    itm_score_list = []
    segmented_img = img.copy()
    if label in COCO_CLASSES:
        detections = yolov7_detector.predict(img, agnostic_nms=cfg.yolo.agnostic_nms,
                                             conf_thres=cfg.yolo.confidence_threshold_yolo, iou_thres=cfg.yolo.iou_threshold_yolo)
        for idx in range(len(detections.logits)):
            label_detected = detections.phrases[idx]
            score = detections.logits[idx].item()
            if detections.phrases[idx] == label:
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                )
                img_detected = crop_and_expand_box(img, detections, idx)
                # cv2.imshow(f"img_detected{idx}", img_detected)
                cosine, itm_score = get_itm_message(img_detected, label)
                print(f"cosine: {cosine:.3f}, itm_score: {itm_score:.3f}")
                score_list.append(score)
                object_masks_list.append(object_mask)
                cosine_list.append(cosine)
                itm_score_list.append(itm_score)

    else:
        detections = dino_detector.predict(img, caption=label, 
                                           box_threshold=cfg.groundingDINO.confidence_threshold_dino, text_threshold=cfg.groundingDINO.text_threshold)
        for idx in range(len(detections.logits)):
            label_detected = detections.phrases[idx]
            score = detections.logits[idx].item()
            if score > cfg.groundingDINO.confidence_threshold_dino:
                segmented_img, object_mask = get_segmentation(
                    segmented_img, idx, detections, img, label_detected, score, color=(255, 0, 0)
                )
                score_list.append(score)
                object_masks_list.append(object_mask)
                img_detected = crop_and_expand_box(img, detections, idx)
                # cv2.imshow(f"img_detected{idx}", img_detected)
                cosine, itm_score = get_itm_message(img_detected, label)
                print(f"cosine: {cosine}, itm_score: {itm_score}")
                cosine_list.append(cosine)
                itm_score_list.append(itm_score)
    
    return segmented_img, score_list, object_masks_list, cosine_list, itm_score_list


def crop_and_expand_box(img, detections, idx, expand_pixels=0.4):
    # Get bounding box coordinates in [x_min, y_min, x_max, y_max] format
    x_min, y_min, x_max, y_max = detections.boxes[idx]
    x_min = int(x_min * img.shape[1])
    y_min = int(y_min * img.shape[0])
    x_max = int(x_max * img.shape[1])
    y_max = int(y_max * img.shape[0])

    # Expand the box outward; clamp to image boundaries
    x_min = max(int(x_min*(1-expand_pixels)), 0)
    y_min = max(int(y_min*(1-expand_pixels)), 0)
    x_max = min(int(x_max*(1+expand_pixels)), img.shape[1] - 1)
    y_max = min(int(y_max*(1+expand_pixels)), img.shape[0] - 1)

    # Crop the image to keep only the box region
    img_detected = img[y_min:y_max+1, x_min:x_max+1]

    return img_detected
