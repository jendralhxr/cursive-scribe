from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks  # pip install scipy


def remove_contiguous_red_lines(
    color_img: np.ndarray,
    red_diff_thresh: int = 45,
    min_red_value: int = 90,
    min_line_length: int = 80,
) -> np.ndarray:
    """
    Detect and erase contiguous red lines on the spread before thresholding.
    Works in BGR space: high R, lower G and B.
    """
    cleaned = color_img.copy()
    b = cleaned[:, :, 0].astype(np.int16)
    g = cleaned[:, :, 1].astype(np.int16)
    r = cleaned[:, :, 2].astype(np.int16)

    red_mask = (
        (r >= min_red_value)
        & ((r - g) >= red_diff_thresh)
        & ((r - b) >= red_diff_thresh)
    ).astype(np.uint8) * 255

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, close_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(red_closed, connectivity=8)
    contiguous_line_mask = np.zeros_like(red_mask)

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        major_span = max(w, h)
        if major_span >= min_line_length and area >= min_line_length * 2:
            contiguous_line_mask[labels == label_id] = 255

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    line_region = cv2.dilate(contiguous_line_mask, dilate_kernel, iterations=1)

    if np.any(line_region > 0):
        cleaned = cv2.inpaint(cleaned, line_region, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    return cleaned


def binarize_for_projection(gray: np.ndarray) -> np.ndarray:
    """Return a binary mask where ink pixels are 1 and background is 0."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return (thresh > 0).astype(np.uint8)


def rotate_image(
    img: np.ndarray,
    angle: float,
    border_value: int | tuple[int, int, int],
) -> np.ndarray:
    """Rotate an image around its center without cropping corners excessively."""
    if abs(angle) < 1e-4:
        return img
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR if img.ndim == 3 else cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def find_and_apply_optimal_rotation(
    page_color: np.ndarray,
    page_ink: np.ndarray,
    angle_range: float = 5.0,
    coarse_step: float = 0.5,
    fine_step: float = 0.1,
    eval_max_width: int = 800,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate candidate rotation angles using horizontal projection profile variance.
    Maximizing variance aligns text lines horizontally, creating sharpest peaks and valleys.
    Returns (rotated_color, rotated_ink, best_angle).
    """
    h, w = page_ink.shape
    if w > eval_max_width:
        scale = eval_max_width / float(w)
        small_ink = cv2.resize(
            page_ink,
            (eval_max_width, max(1, int(h * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        small_ink = page_ink

    sh, sw = small_ink.shape
    center = (sw / 2.0, sh / 2.0)

    def score_angle(deg: float) -> float:
        rot_mat = cv2.getRotationMatrix2D(center, deg, 1.0)
        rotated = cv2.warpAffine(
            small_ink,
            rot_mat,
            (sw, sh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        h_proj = np.sum(rotated, axis=1, dtype=np.float64)
        return float(np.var(h_proj))

    # Coarse search across [-angle_range, +angle_range]
    coarse_angles = np.arange(-angle_range, angle_range + coarse_step / 2, coarse_step)
    best_angle = max(coarse_angles, key=score_angle)

    # Fine search around the best coarse angle
    fine_angles = np.arange(
        best_angle - coarse_step,
        best_angle + coarse_step + fine_step / 2,
        fine_step,
    )
    best_angle = float(max(fine_angles, key=score_angle))

    # Estimate background color from image borders so rotated corners blend naturally
    border_pixels = np.concatenate(
        [page_color[0, :], page_color[-1, :], page_color[:, 0], page_color[:, -1]],
        axis=0,
    )
    bg_bgr = tuple(int(c) for c in np.median(border_pixels, axis=0))

    rotated_color = rotate_image(page_color, best_angle, border_value=bg_bgr)
    rotated_ink = rotate_image(page_ink, best_angle, border_value=0)

    return rotated_color, rotated_ink, best_angle


def smooth_horizontal_projection(
    page_ink: np.ndarray,
    smooth_window: int = 21,
) -> np.ndarray:
    """
    Compute and smooth the horizontal projection profile (ink pixel count per row y)
    using a 1D moving-average box filter.
    """
    h_proj = np.sum(page_ink, axis=1).astype(np.float64)
    win = max(3, smooth_window if smooth_window % 2 == 1 else smooth_window + 1)
    kernel = np.ones(win, dtype=np.float64) / win
    padded = np.pad(h_proj, pad_width=win // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def find_projection_valleys(
    h_smooth: np.ndarray,
    min_valley_distance: int = 16,
    prominence_ratio: float = 0.05,
) -> list[int]:
    """
    Find row indices y of local minima (valleys) in the smoothed horizontal projection.
    Includes top (0) and bottom (len - 1) boundaries as outer valley bounds.
    """
    n = len(h_smooth)
    if n == 0:
        return []

    max_val = float(np.max(h_smooth))
    if max_val <= 0:
        return [0, n - 1]

    inverted = max_val - h_smooth
    min_prominence = max(1.0, max_val * prominence_ratio)

    valley_indices, _ = find_peaks(
        inverted,
        distance=max(1, min_valley_distance),
        prominence=min_prominence,
    )

    valleys = [0] + [int(idx) for idx in valley_indices] + [n - 1]
    deduped: list[int] = []
    for v in valleys:
        if not deduped or v > deduped[-1]:
            deduped.append(v)
    return deduped


def extract_lines_valley_to_valley(
    page_color: np.ndarray,
    page_ink: np.ndarray,
    smooth_window: int = 21,
    min_valley_distance: int = 16,
    min_line_height: int = 12,
    prominence_ratio: float = 0.05,
) -> tuple[list[np.ndarray], list[int], np.ndarray, list[int]]:
    """
    Smooth the horizontal projection profile and crop color lines strictly
    from one valley row index to the next valley row index.
    Returns (line_crops, line_heights, h_smooth, valleys).
    """
    h_smooth = smooth_horizontal_projection(page_ink, smooth_window=smooth_window)
    valleys = find_projection_valleys(
        h_smooth,
        min_valley_distance=min_valley_distance,
        prominence_ratio=prominence_ratio,
    )

    line_crops: list[np.ndarray] = []
    line_heights: list[int] = []

    for v_start, v_end in zip(valleys[:-1], valleys[1:]):
        height = v_end - v_start
        if height < min_line_height:
            continue

        band_peak = float(np.max(h_smooth[v_start : v_end + 1]))
        if band_peak <= float(np.max(h_smooth)) * 0.03:
            continue

        crop = page_color[v_start:v_end, :]
        if crop.size == 0:
            continue

        line_crops.append(crop)
        line_heights.append(int(crop.shape[0]))

    return line_crops, line_heights, h_smooth, valleys


def draw_projection_overlay_on_page(
    page_color: np.ndarray,
    h_smooth: np.ndarray,
    valleys: list[int],
    filename: str = "",
    rotation_deg: float = 0.0,
    output_path: Path | None = None,
    show_plot: bool = True,
) -> None:
    """
    Draw the horizontal projection histogram directly over the extracted page
    and display/save the resulting plot.
    """
    h, w = page_color.shape[:2]
    y_coords = np.arange(h)
    max_val = float(np.max(h_smooth)) if len(h_smooth) > 0 else 1.0
    if max_val <= 0:
        max_val = 1.0

    max_bar_width = w * 0.35
    scaled_proj = (h_smooth / max_val) * max_bar_width

    page_rgb = cv2.cvtColor(page_color, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(page_rgb)

    ax.fill_betweenx(
        y_coords,
        w - scaled_proj,
        w,
        color="cyan",
        alpha=0.35,
        label="Smoothed Horizontal Projection",
    )
    ax.plot(
        w - scaled_proj,
        y_coords,
        color="blue",
        linewidth=1.5,
    )

    for vy in valleys:
        if 0 < vy < h - 1:
            ax.axhline(vy, color="lime", linestyle="--", linewidth=0.9, alpha=0.85)

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    title_suffix = f" {filename}" if filename else ""
    ax.set_title(f"Extracted Page{title_suffix} (rot: {rotation_deg:+.2f}°)")
    ax.set_xlabel("Width (px) + Scaled Projection")
    ax.set_ylabel("Row y (px)")
    ax.legend(loc="upper left")
    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close(fig)


def plot_line_height_histogram(
    heights: list[int],
    output_path: Path,
    bins: int = 20,
    show_plot: bool = False,
) -> None:
    """Plot and save a histogram of extracted line heights (in pixels)."""
    if not heights:
        print("No line heights recorded; skipping histogram plot.")
        return

    arr = np.array(heights, dtype=np.float64)
    counts, edges = np.histogram(arr, bins=bins)

    plt.figure(figsize=(9, 5))
    plt.hist(arr, bins=bins, edgecolor="black", alpha=0.8)
    plt.axvline(np.median(arr), color="red", linestyle="--", linewidth=1.5, label=f"Median: {np.median(arr):.1f} px")
    plt.axvline(np.mean(arr), color="orange", linestyle=":", linewidth=1.5, label=f"Mean: {np.mean(arr):.1f} px")
    plt.title("Distribution of Extracted Line Heights")
    plt.xlabel("Line Height (pixels)")
    plt.ylabel("Number of Lines")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()

    print(
        f"Lines: {len(arr)} | Min: {arr.min():.0f} px | Median: {np.median(arr):.1f} px "
        f"| Mean: {np.mean(arr):.1f} px | Max: {arr.max():.0f} px"
    )
    for i, c in enumerate(counts):
        print(f"  [{edges[i]:.1f}, {edges[i+1]:.1f}) px: {int(c)}")


def process_book_file(
    input_path: Path,
    output_dir: Path,
    smooth_window: int = 21,
    min_valley_distance: int = 16,
    min_line_height: int = 12,
    prominence_ratio: float = 0.05,
    max_rotation_deg: float = 5.0,
    show_overlay_for_first_page: bool = True,
) -> tuple[list[Path], list[int]]:
    """Process one single-page image and save color line PNGs as <stem>_v1_l<l>.png."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_color = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if raw_color is None:
        raise ValueError(f"Could not read image: {input_path}")

    # Remove contiguous red lines before grayscale conversion & thresholding
    clean_color = remove_contiguous_red_lines(raw_color)
    gray = cv2.cvtColor(clean_color, cv2.COLOR_BGR2GRAY)
    ink = binarize_for_projection(gray)

    # Skip split_two_pages(); treat the full image as a single page tuple
    pages = [(clean_color, gray, ink)]

    saved_files: list[Path] = []
    all_heights: list[int] = []
    stem = input_path.stem

    for v_idx, (page_color, _, page_ink) in enumerate(pages, start=1):
        # Evaluate and apply optimum deskew rotation before valley-to-valley cropping
        rot_color, rot_ink, best_angle = find_and_apply_optimal_rotation(
            page_color,
            page_ink,
            angle_range=max_rotation_deg,
        )

        lines, heights, h_smooth, valleys = extract_lines_valley_to_valley(
            rot_color,
            rot_ink,
            smooth_window=smooth_window,
            min_valley_distance=min_valley_distance,
            min_line_height=min_line_height,
            prominence_ratio=prominence_ratio,
        )

        overlay_path = output_dir / f"{stem}_v{v_idx}_projection.png"
        draw_projection_overlay_on_page(
            page_color=rot_color,
            h_smooth=h_smooth,
            valleys=valleys,
            filename=input_path.name,
            rotation_deg=best_angle,
            output_path=overlay_path,
            show_plot=(show_overlay_for_first_page and v_idx == 1),
        )

        for l_idx, (line_img, h_px) in enumerate(zip(lines, heights), start=1):
            out_path = output_dir / f"{stem}_v{v_idx}_l{l_idx}.png"
            cv2.imwrite(str(out_path), line_img)
            saved_files.append(out_path)
            all_heights.append(h_px)

    return saved_files, all_heights


def process_directory(
    input_dir: str,
    output_dir: str,
    hist_path: str = "line_height_histogram.png",
    bins: int = 20,
    smooth_window: int = 21,
    min_valley_distance: int = 16,
    min_line_height: int = 12,
    prominence_ratio: float = 0.05,
    max_rotation_deg: float = 5.0,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    files = sorted(
        p for p in in_path.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    dataset_heights: list[int] = []
    for file_idx, file_path in enumerate(files):
        saved, heights = process_book_file(
            file_path,
            out_path,
            smooth_window=smooth_window,
            min_valley_distance=min_valley_distance,
            min_line_height=min_line_height,
            prominence_ratio=prominence_ratio,
            max_rotation_deg=max_rotation_deg,
            show_overlay_for_first_page=(file_idx == 0),
        )
        dataset_heights.extend(heights)
        print(f"{file_path.name}: saved {len(saved)} color line PNGs")

    plot_line_height_histogram(dataset_heights, Path(hist_path), bins=bins, show_plot=True)


if __name__ == "__main__":
    process_directory(
        input_dir=".",
        output_dir="extracted_lines",
        hist_path="line_height_histogram.png",
        bins=20,
        smooth_window=30,
        min_valley_distance=40,
        min_line_height=80,
        prominence_ratio=0.05,
        max_rotation_deg=5.0,
    )