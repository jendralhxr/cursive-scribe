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

    # Candidate red pixels
    red_mask = (
        (r >= min_red_value)
        & ((r - g) >= red_diff_thresh)
        & ((r - b) >= red_diff_thresh)
    ).astype(np.uint8) * 255

    # Bridge tiny gaps inside a red stroke
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, close_kernel)

    # Keep only contiguous components large/long enough to be a line rather than a speck
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(red_closed, connectivity=8)
    contiguous_line_mask = np.zeros_like(red_mask)

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        major_span = max(w, h)
        if major_span >= min_line_length and area >= min_line_length * 2:
            contiguous_line_mask[labels == label_id] = 255

    # Dilate slightly to cover anti-aliased edges of the red line
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    line_region = cv2.dilate(contiguous_line_mask, dilate_kernel, iterations=1)

    if np.any(line_region > 0):
        # Fill removed line pixels using nearby non-ink/background pixels
        cleaned = cv2.inpaint(cleaned, line_region, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    return cleaned


def binarize_for_projection(gray: np.ndarray) -> np.ndarray:
    """Return a binary mask where ink pixels are 1 and background is 0."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return (thresh > 0).astype(np.uint8)


def split_two_pages(
    color_img: np.ndarray,
    gray: np.ndarray,
    ink: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Split a two-page spread using a vertical projection histogram around the gutter.
    Returns list of (color_page, gray_page, ink_page) in Arabic reading order (right, then left).
    """
    _, w = ink.shape
    v_proj = np.sum(ink, axis=0).astype(np.float32)

    kernel_size = max(15, (w // 100) | 1)
    v_smooth = cv2.GaussianBlur(v_proj.reshape(1, -1), (kernel_size, 1), 0).ravel()

    search_start = int(w * 0.35)
    search_end = int(w * 0.65)
    gutter_x = search_start + int(np.argmin(v_smooth[search_start:search_end]))

    right_tuple = (color_img[:, gutter_x:], gray[:, gutter_x:], ink[:, gutter_x:])
    left_tuple = (color_img[:, :gutter_x], gray[:, :gutter_x], ink[:, :gutter_x])

    # Swap to [left_tuple, right_tuple] if your scans follow left-to-right page order
    return [right_tuple, left_tuple]


def smooth_horizontal_projection(
    page_ink: np.ndarray,
    smooth_window: int = 21,
) -> np.ndarray:
    """
    Compute and smooth the horizontal projection profile (ink pixel count per row y)
    using a 1D moving-average box filter.
    Increase `smooth_window` for stronger smoothing; decrease it for lighter smoothing.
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

    # Scale projection values to fit cleanly within ~35% of the page width
    max_bar_width = w * 0.35
    scaled_proj = (h_smooth / max_val) * max_bar_width

    page_rgb = cv2.cvtColor(page_color, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(page_rgb)

    # Filled horizontal projection histogram extending inward from the right edge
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

    # Draw horizontal valley boundary lines across the page
    for vy in valleys:
        if 0 < vy < h - 1:
            ax.axhline(vy, color="lime", linestyle="--", linewidth=0.9, alpha=0.85)

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    title_suffix = f" {filename}" if filename else ""
    ax.set_title(f"Extracted Page{title_suffix}")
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
    show_overlay_for_first_page: bool = True,
) -> tuple[list[Path], list[int]]:
    """Process one color book spread image and save color line PNGs as <stem>_v<v>_l<l>.png."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_color = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if raw_color is None:
        raise ValueError(f"Could not read image: {input_path}")

    # Remove contiguous red lines before grayscale conversion & thresholding
    clean_color = remove_contiguous_red_lines(raw_color)
    gray = cv2.cvtColor(clean_color, cv2.COLOR_BGR2GRAY)
    ink = binarize_for_projection(gray)
    pages = split_two_pages(clean_color, gray, ink)

    saved_files: list[Path] = []
    all_heights: list[int] = []
    stem = input_path.stem

    for v_idx, (page_color, _, page_ink) in enumerate(pages, start=1):
        lines, heights, h_smooth, valleys = extract_lines_valley_to_valley(
            page_color,
            page_ink,
            smooth_window=smooth_window,
            min_valley_distance=min_valley_distance,
            min_line_height=min_line_height,
            prominence_ratio=prominence_ratio,
        )

        overlay_path = output_dir / f"{stem}_v{v_idx}_projection.png"
        draw_projection_overlay_on_page(
            page_color=page_color,
            h_smooth=h_smooth,
            valleys=valleys,
            filename=input_path.name,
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
        smooth_window=30,       # Increase for stronger smoothing, decrease for weaker smoothing
        min_valley_distance=40,
        min_line_height=80,
        prominence_ratio=0.05,
    )