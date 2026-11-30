import time
import cv2
import numpy as np

# Global state for interactive cloth calibration
sampled_pixels = []
drawing_box = False
box_start = (-1, -1)
box_end = (-1, -1)
current_hsv = None
show_mask_debug = False


def nothing(x):
    """Callback placeholder for OpenCV trackbars."""
    pass


def capture_background_with_countdown(camera, window_name, seconds=3, num_frames=45):
    """Show a countdown so you can step out of frame, then capture a clean median background."""
    start_time = time.time()
    while True:
        ret, frame = camera.read()
        if not ret:
            continue
        frame = np.flip(frame, axis=1)
        remaining = seconds - int(time.time() - start_time)

        if remaining <= 0:
            break

        display = frame.copy()
        cv2.putText(
            display,
            f"STEP OUT OF FRAME! Capturing in {remaining}...",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3,
        )
        cv2.imshow(window_name, display)
        cv2.waitKey(1)

    frames = []
    for _ in range(num_frames):
        ret, frame = camera.read()
        if ret:
            frames.append(np.flip(frame, axis=1))

    median_bg = np.median(frames, axis=0).astype(np.uint8)
    return median_bg.astype(np.float32)


def mouse_handler(event, x, y, flags, param):
    """Drag a small box strictly in the CENTER of your cloth (away from fingers)."""
    global sampled_pixels, drawing_box, box_start, box_end, current_hsv

    if current_hsv is None:
        return

    h_img, w_img, _ = current_hsv.shape

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing_box = True
        box_start = (x, y)
        box_end = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing_box:
        box_end = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and drawing_box:
        drawing_box = False
        box_end = (x, y)

        x1, x2 = sorted([max(0, box_start[0]), min(w_img, box_end[0])])
        y1, y2 = sorted([max(0, box_start[1]), min(h_img, box_end[1])])

        if (x2 - x1) < 6 or (y2 - y1) < 6:
            x1, x2 = max(0, x - 7), min(w_img, x + 8)
            y1, y2 = max(0, y - 7), min(h_img, y + 8)

        patch = current_hsv[y1:y2, x1:x2].reshape(-1, 3)
        sampled_pixels = [patch]
        print(f"Calibrated cloth from {len(patch)} center pixels.")

    elif event == cv2.EVENT_RBUTTONDOWN and len(sampled_pixels) > 0:
        x1, x2 = max(0, x - 5), min(w_img, x + 6)
        y1, y2 = max(0, y - 5), min(h_img, y + 6)
        patch = current_hsv[y1:y2, x1:x2].reshape(-1, 3)
        sampled_pixels.append(patch)
        print("Added extra cloth shade sample.")


def compute_hsv_bounds(pixels_list, hue_margin, sv_margin):
    """Compute tight HSV bounds using 10th-90th percentiles to reject stray edge/skin pixels."""
    all_pixels = np.vstack(pixels_list)
    h_vals = all_pixels[:, 0].astype(np.int32)
    s_vals = all_pixels[:, 1].astype(np.int32)
    v_vals = all_pixels[:, 2].astype(np.int32)

    # Saturation floor of 45 blocks dull skin tones, shadows, and neutral walls
    s_low = max(45, int(np.percentile(s_vals, 10)) - sv_margin)
    s_high = min(255, int(np.percentile(s_vals, 90)) + sv_margin)
    v_low = max(30, int(np.percentile(v_vals, 10)) - sv_margin)
    v_high = min(255, int(np.percentile(v_vals, 90)) + sv_margin)

    # Handle circular Hue wrap-around near 0/180 (red/pink/magenta)
    h_shifted = (h_vals + 90) % 180
    span_normal = np.percentile(h_vals, 90) - np.percentile(h_vals, 10)
    span_shifted = np.percentile(h_shifted, 90) - np.percentile(h_shifted, 10)

    if span_shifted < span_normal:
        low_h = int(np.percentile(h_shifted, 10) - hue_margin - 90) % 180
        high_h = int(np.percentile(h_shifted, 90) + hue_margin - 90) % 180
    else:
        low_h = max(0, int(np.percentile(h_vals, 10)) - hue_margin)
        high_h = min(179, int(np.percentile(h_vals, 90)) + hue_margin)

    return low_h, high_h, s_low, s_high, v_low, v_high


def build_cloak_only_mask(hsv_frame, bounds, min_area=3000):
    """Isolate ONLY the single largest cloth contour so your face and body stay visible."""
    low_h, high_h, s_low, s_high, v_low, v_high = bounds

    if low_h > high_h:
        m1 = cv2.inRange(hsv_frame, np.array([0, s_low, v_low]), np.array([high_h, s_high, v_high]))
        m2 = cv2.inRange(hsv_frame, np.array([low_h, s_low, v_low]), np.array([179, s_high, v_high]))
        raw_mask = cv2.bitwise_or(m1, m2)
    else:
        raw_mask = cv2.inRange(hsv_frame, np.array([low_h, s_low, v_low]), np.array([high_h, s_high, v_high]))

    # Strong morphological opening separates fingers/arms from the cloth
    kernel_open = np.ones((5, 5), np.uint8)
    kernel_close = np.ones((7, 7), np.uint8)
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    # Keep ONLY the single largest contour (the cloak itself)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    filtered_mask = np.zeros_like(cleaned)
    if valid_contours:
        largest_cloak = max(valid_contours, key=cv2.contourArea)
        cv2.drawContours(filtered_mask, [largest_cloak], -1, 255, thickness=cv2.FILLED)

    filtered_mask = cv2.dilate(filtered_mask, kernel_open, iterations=1)
    return cv2.GaussianBlur(filtered_mask, (15, 15), 0)


def main():
    global sampled_pixels, current_hsv, show_mask_debug

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    time.sleep(1)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

    window_name = "Invisibility Cloak"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_handler)

    cv2.createTrackbar("Hue Margin", window_name, 4, 25, nothing)
    cv2.createTrackbar("Shade Margin", window_name, 22, 80, nothing)
    cv2.createTrackbar("Min Cloak Size", window_name, 25, 100, nothing)

    bg_float = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = np.flip(frame, axis=1)
        blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)
        current_hsv = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)

        if bg_float is None:
            output = frame.copy()
            cv2.putText(
                output,
                "Step 1: Press SPACE, then step out of camera view",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )

        elif len(sampled_pixels) == 0:
            output = frame.copy()
            cv2.putText(
                output,
                "Step 2: Drag a small box in the CENTER of your cloth",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

        else:
            hue_margin = cv2.getTrackbarPos("Hue Margin", window_name)
            sv_margin = cv2.getTrackbarPos("Shade Margin", window_name)
            min_area = cv2.getTrackbarPos("Min Cloak Size", window_name) * 150

            bounds = compute_hsv_bounds(sampled_pixels, hue_margin, sv_margin)
            alpha_mask = build_cloak_only_mask(current_hsv, bounds, min_area=min_area)

            if show_mask_debug:
                output = cv2.cvtColor(alpha_mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(
                    output,
                    "MASK VIEW: Only cloth should be white (Press 'm' to exit)",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                alpha = (alpha_mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
                blended = bg_float * alpha + frame.astype(np.float32) * (1.0 - alpha)
                output = blended.astype(np.uint8)

        if drawing_box:
            cv2.rectangle(output, box_start, box_end, (0, 255, 255), 2)

        cv2.imshow(window_name, output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" ") or key == ord("r"):
            bg_float = capture_background_with_countdown(cap, window_name, seconds=3)
            print("Clean background captured!")
        elif key == ord("c"):
            sampled_pixels = []
            print("Selection cleared.")
        elif key == ord("m"):
            show_mask_debug = not show_mask_debug

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
