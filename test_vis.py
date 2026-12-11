import torch
import torch.utils.data
import utils
import numpy as np
import transforms as T
import random
from bert.modeling_bert import BertModel
from lib import segmentation
import os
import cv2
import matplotlib.pyplot as plt
import time
import datetime


# -------------------------- 1. Visualization utilities --------------------------
def init_vis_dir(save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    print(f"[Vis Info] Visualization results will be saved to: {save_dir}")


def denormalize_image(image_tensor):
    if image_tensor.ndim == 4:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(image_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(image_tensor.device)
        image_denorm = image_tensor * std + mean
        image_denorm = torch.clamp(image_denorm, 0, 1)
        image_np = image_denorm[0].permute(1, 2, 0).cpu().numpy()
    else:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(image_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(image_tensor.device)
        image_denorm = image_tensor * std + mean
        image_denorm = torch.clamp(image_denorm, 0, 1)
        image_np = image_denorm.permute(1, 2, 0).cpu().numpy()
    return (image_np * 255).astype(np.uint8)


def save_image(img, save_path, image_id, suffix):
    """Utility to save a single image"""
    filename = f"image_{image_id:04d}_{suffix}.png"
    save_file = os.path.join(save_path, filename)
    if len(img.shape) == 2:
        cv2.imwrite(save_file, img)
    else:
        cv2.imwrite(save_file, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def visualize_single(image_np, target_mask, pred_mask, save_path, image_id):
    """
    Save 4 separate images:
    1. raw image
    2. GT mask gt
    3. predicted mask pred
    4. red overlay on the raw image pred_overlay
    """
    # Mask processing
    target_mask = (target_mask * 255).astype(np.uint8)
    pred_mask = (pred_mask * 255).astype(np.uint8)
    pred_bin = (pred_mask > 0).astype(np.uint8)

    # Red overlay (same effect as your original 4-in-1 image)
    pred_rgb = np.zeros_like(image_np)
    pred_rgb[pred_bin == 1] = [255, 0, 0]
    pred_overlay = cv2.addWeighted(image_np, 0.5, pred_rgb, 0.5, 0)

    # Save the four images
    save_image(image_np, save_path, image_id, "raw")
    save_image(target_mask, save_path, image_id, "gt")
    save_image(pred_mask, save_path, image_id, "pred")
    save_image(pred_overlay, save_path, image_id, "pred_overlay")


# -------------------------- 2. Dataset loading --------------------------
def get_dataset(image_set, transform, args):
    if args.dataset == "rrsisd":
        from data.rrsisd_refer_bert import ReferDataset
    elif args.dataset == "refsegrs":
        from data.refsegrs_refer_bert import ReferDataset
    else:
        raise ValueError(f"[Error] Unsupported dataset type: {args.dataset}")

    ds = ReferDataset(
        args,
        split=image_set,
        image_transforms=transform,
        target_transforms=None,
        eval_mode=True
    )
    num_classes = 2
    print(f"[Data Info] Loaded {args.dataset} dataset - {image_set} split, {len(ds)} samples in total")
    return ds, num_classes


# -------------------------- 3. Evaluation function --------------------------
def evaluate(model, data_loader, bert_model, device, vis_save_dir):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    start_time = time.time()

    cum_I = 0
    cum_U = 0
    eval_seg_iou_list = [0.5, 0.6, 0.7, 0.8, 0.9]
    seg_correct = np.zeros(len(eval_seg_iou_list), dtype=np.int32)
    seg_total = 0
    mean_IoU = []
    header = "Test Evaluation"

    with torch.no_grad():
        for data in metric_logger.log_every(data_loader, 100, header):
            image, target, sentences, attentions, target_masks, position_masks, _, image_id = data
            image_id = image_id.cpu().item()

            image = image.to(device)
            target = target.to(device)
            sentences = sentences.to(device)
            attentions = attentions.to(device)
            target_masks = target_masks.to(device)
            position_masks = position_masks.to(device)

            sentences = sentences.squeeze(1)
            attentions = attentions.squeeze(1)
            target_masks = target_masks.squeeze(1)
            position_masks = position_masks.squeeze(1)

            image_np = denormalize_image(image)
            target_np = target.cpu().numpy()[0]
            target_np = np.where(target_np > 0, 1, 0)

            for j in range(sentences.size(0)):
                if bert_model is not None:
                    last_hidden_states = bert_model(sentences[:, :, j], attention_mask=attentions[:, :, j])[0]
                    embedding = last_hidden_states.permute(0, 2, 1)
                    output = model(image, embedding, l_mask=attentions[:, :, j].unsqueeze(-1))
                else:
                    output = model(image, sentences, attentions, target_masks, position_masks)

                output = output.cpu()
                pred_mask = output.argmax(1).numpy()[0]
                I, U = computeIoU(pred_mask, target_np)
                this_iou = I / U if U != 0 else 0.0

                mean_IoU.append(this_iou)
                cum_I += I
                cum_U += U

                for n, iou_thresh in enumerate(eval_seg_iou_list):
                    seg_correct[n] += 1 if this_iou >= iou_thresh else 0
                seg_total += 1

                # ===================== Core: output a single image =====================
                visualize_single(
                    image_np=image_np,
                    target_mask=target_np,
                    pred_mask=pred_mask,
                    save_path=vis_save_dir,
                    image_id=image_id
                )

            del image, target, sentences, attentions, target_masks, position_masks, output
            if 'pred_mask' in locals():
                del pred_mask
            if bert_model is not None and 'last_hidden_states' in locals():
                del last_hidden_states, embedding
            del image_id

    mean_IoU = np.array(mean_IoU)
    mIoU = np.mean(mean_IoU)
    overall_IoU = cum_I / cum_U if cum_U != 0 else 0.0
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))

    print("\n" + "=" * 60)
    print("                      Test Set Evaluation Results")
    print("=" * 60)
    print(f"Total Test Samples: {seg_total}")
    print(f"Mean IoU (mIoU):    {mIoU * 100:.2f}%")
    print(f"Overall IoU:        {overall_IoU * 100:.2f}%")
    print("\nPrecision@IoU Thresholds:")
    for n, iou_thresh in enumerate(eval_seg_iou_list):
        print(f"  IoU={iou_thresh}: {seg_correct[n] * 100. / seg_total:.2f}% ({seg_correct[n]}/{seg_total})")
    print(f"\nTotal Evaluation Time: {total_time_str}")
    print(f"Average Time Per Sample: {total_time / seg_total:.2f} seconds")
    print("=" * 60)


# -------------------------- 4. Image transforms --------------------------
def get_transform(args):
    transforms = [
        T.Resize(args.img_size, args.img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    return T.Compose(transforms)


# -------------------------- 5. IoU computation --------------------------
def computeIoU(pred_seg, gd_seg):
    I = np.sum(np.logical_and(pred_seg, gd_seg))
    U = np.sum(np.logical_or(pred_seg, gd_seg))
    return I, U


# -------------------------- 6. Main function --------------------------
def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device Info] Using computing device: {device}")
    if device.type == "cuda":
        print(f"[Device Info] GPU Model: {torch.cuda.get_device_name(0)}")

    transform = get_transform(args)
    dataset_test, _ = get_dataset(args.split, transform, args)
    test_sampler = torch.utils.data.SequentialSampler(dataset_test)
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=1,
        sampler=test_sampler,
        num_workers=args.workers,
        pin_memory=True if device.type == "cuda" else False
    )

    print(f"\n[Model Info] Loading segmentation model: {args.model}")
    single_model = segmentation.__dict__[args.model](pretrained="", args=args)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    single_model.load_state_dict(checkpoint["model"], strict=False)
    model = single_model.to(device)
    print(f"[Model Info] Model loaded successfully from: {args.resume}")

    bert_model = None
    if args.model != "lavt_one":
        print(f"\n[BERT Info] Loading BERT model from: {args.ck_bert}")
        single_bert_model = BertModel.from_pretrained(args.ck_bert)
        if args.ddp_trained_weights:
            single_bert_model.pooler = None
        single_bert_model.load_state_dict(checkpoint["bert_model"])
        bert_model = single_bert_model.to(device)
        print(f"[BERT Info] BERT model loaded successfully")

    # Save directory
    vis_save_dir = os.path.join("experiments", args.dataset, "test_vis_single")
    init_vis_dir(vis_save_dir)
    print(f"\n[Eval Info] Starting test set evaluation...")
    evaluate(model, data_loader_test, bert_model, device=device, vis_save_dir=vis_save_dir)
    print(f"\n[Eval Info] Evaluation completed! All results saved to: {vis_save_dir}")


# -------------------------- 7. Entry point --------------------------
if __name__ == "__main__":
    from args import get_parser
    parser = get_parser()
    args = parser.parse_args()

    print("=" * 60)
    print("                      Test Configuration")
    print("=" * 60)
    print(f"Dataset:         {args.dataset}")
    print(f"Test Split:      {args.split}")
    print(f"Image Size:      {args.img_size}x{args.img_size}")
    print(f"Model Name:      {args.model}")
    print(f"Checkpoint Path: {args.resume}")
    print(f"BERT Path:       {args.ck_bert if args.model != 'lavt_one' else 'Not Required'}")
    print(f"Workers:         {args.workers}")
    print(f"Device:          {args.device}")
    print("=" * 60)

    main(args)
