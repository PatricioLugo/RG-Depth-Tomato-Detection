'''
RGB + depth frames -> masked RGB frames
'''

from pathlib import Path
import cv2
import numpy as np
    
def mask_rgb_by_depth(depth_path, rgb_path, max_m, min_m, hole_fill_kernel_size=15
):
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) 
    if rgb is None or depth is None:
        return None

    raw_mask = (depth >= int(min_m * 1000)) & (depth <= int(max_m * 1000))
    mask_8u = (raw_mask * 255).astype(np.uint8)

    if hole_fill_kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (hole_fill_kernel_size, hole_fill_kernel_size)
        )
        mask_cleaned = cv2.morphologyEx(mask_8u, cv2.MORPH_CLOSE, kernel)
    else:
        mask_cleaned = mask_8u

    return cv2.bitwise_and(rgb, rgb, mask=mask_cleaned)


def batch_process_subfolders(data_dir, output_dir, max_threshold_m, min_threshold_m):

    base_path = Path(data_dir)
    rgb_dir = base_path / "rgb"
    depth_dir = base_path / "depth"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_files = sorted(
        [
            p
            for p in rgb_dir.glob("rgb_*")
            if p.suffix.lower() in [".jpg", ".jpeg"]
        ]
    )

    for rgb_p in rgb_files:

        depth_filename = rgb_p.stem.replace("rgb_", "depth_") + ".png"
        depth_p = depth_dir / depth_filename

        if not depth_p.exists():
            print(
                f"Skipping {rgb_p.name}: matching file not found at {depth_p}"
            )
            continue

        masked = mask_rgb_by_depth(
            depth_path=str(depth_p),
            rgb_path=str(rgb_p),
            max_m=max_threshold_m,
            min_m=min_threshold_m,
        )

        out_path = out_dir / f"masked_{rgb_p.stem}.jpg"
        cv2.imwrite(str(out_path), masked)

    print(f"Done. Processed images saved to {out_dir}")


if __name__ == "__main__":
    batch_process_subfolders(
        data_dir="./Day2/row2.3_tov",
        output_dir="./Day2_masked/row11",
        max_threshold_m=1.10,
        min_threshold_m=0.25,
    )