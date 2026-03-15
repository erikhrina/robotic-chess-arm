import os, json
import numpy as np
import cv2
import pyrealsense2 as rs

CALIB_FILE = r"D:\BUas\Year 2\robotic-chess\config\board_corners.json"
SETTINGS_FILE = r"D:\BUas\Year 2\robotic-chess\config\camera_settings.json"
USE_DEVICE_JSON = True

DEPTH_PROFILE = (rs.stream.depth, 848, 480, rs.format.z16, 30)
COLOR_PROFILE = (rs.stream.color, 1280, 720, rs.format.bgr8, 30)

BOARD_PX = 800
INNER_MARGIN = 28
SHIFT_FRAC = 0.25
BOTTOM_SHIFT_EXTRA_PX = 8

DST = np.array([
    [0,           BOARD_PX-1],   # a1 (bottom-left)
    [BOARD_PX-1,  BOARD_PX-1],   # h1 (bottom-right)
    [BOARD_PX-1,  0],            # h8 (top-right)
    [0,           0],            # a8 (top-left)

], dtype=np.float32)

class ChessBoardDepth:
    """
    Use:
        from depth_camera import ChessBoardDepth
        cam = ChessBoardDepth()                       # starts camera
        occ = cam.get_occupancy(threshold=0.02)      # ndarray (8,8) uint8 (1=occupied,0=empty)
        cam.close()

    Parameters you may tune at init:
        inner_margin_px, shift_frac, bottom_shift_extra_px
    """
    def __init__(self,
                 calib_path: str = CALIB_FILE,
                 settings_path: str = SETTINGS_FILE,
                 use_device_json: bool = USE_DEVICE_JSON,
                 inner_margin_px: int = INNER_MARGIN,
                 shift_frac: float = SHIFT_FRAC,
                 bottom_shift_extra_px: int = BOTTOM_SHIFT_EXTRA_PX,
                 board_px: int = BOARD_PX):
        self.inner_margin = int(inner_margin_px)
        self.shift_frac = float(shift_frac)
        self.bottom_shift_extra = int(bottom_shift_extra_px)
        self.board_px = int(board_px)

        # Homography from saved 4-corner calibration (color image basis)
        if not os.path.exists(calib_path):
            raise FileNotFoundError(f"Missing {calib_path} (run corner calibration).")
        with open(calib_path, "r") as f:
            pts = np.array(json.load(f), dtype=np.float32)
        if pts.shape != (4,2):
            raise ValueError("board_corners.json has wrong shape (expected 4x2).")
        self.Hwarp = cv2.getPerspectiveTransform(pts, DST)

        # RealSense setup
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(*DEPTH_PROFILE)
        cfg.enable_stream(*COLOR_PROFILE)
        self.profile = self.pipe.start(cfg)

        # Apply Viewer JSON once (optional)
        if use_device_json and os.path.exists(settings_path):
            rs.serializable_device(self.profile.get_device()).load_json(open(settings_path,"r").read())

        # Align depth → color
        self.align = rs.align(rs.stream.color)

        # Filters that do NOT change resolution (no decimation after align)
        self.spat = rs.spatial_filter()
        self.spat.set_option(rs.option.filter_magnitude, 2)
        self.spat.set_option(rs.option.filter_smooth_alpha, 0.5)
        self.spat.set_option(rs.option.filter_smooth_delta, 20)
        self.temp = rs.temporal_filter()
        self.temp.set_option(rs.option.filter_smooth_alpha, 0.6)
        self.temp.set_option(rs.option.filter_smooth_delta, 40)

        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        self.cell = self.board_px // 8

    def _cell_bounds(self, r: int, c: int):
        """
        Compute ROI bounds for a board cell (r,c) in warped board coords,
        mirroring the same inner-margin & shift logic used in get_occupancy().
        Returns (y0, y1, x0, x1).
        """
        x0 = c*self.cell + self.inner_margin
        x1 = (c+1)*self.cell - self.inner_margin
        y0 = r*self.cell + self.inner_margin
        y1 = (r+1)*self.cell - self.inner_margin

        shift_px = int(self.shift_frac * self.cell)
        if r == 4:
            y0 = max(0, y0 + shift_px//2)
            y1 = max(y0 + 1, y1 + shift_px//2)
        elif r >= 5:
            y0 = max(0, y0 + shift_px + self.bottom_shift_extra)
            y1 = max(y0 + 1, y1 + shift_px - self.bottom_shift_extra)

        x0 = max(0, min(x0, self.board_px-1))
        x1 = max(1, min(x1, self.board_px))
        y0 = max(0, min(y0, self.board_px-1))
        y1 = max(1, min(y1, self.board_px))
        return y0, y1, x0, x1

    def _grab_warped_color(self):
        """
        Grab aligned color frame and warp to board coordinates using
        the same homography as depth. Returns (H,W,3) BGR uint8.
        """
        frames = self.pipe.wait_for_frames()
        frames = self.align.process(frames)
        c = frames.get_color_frame()
        if not c:
            return None
        color_bgr = np.asanyarray(c.get_data())
        board_color = cv2.warpPerspective(color_bgr, self.Hwarp, (self.board_px, self.board_px),
                                          flags=cv2.INTER_LINEAR)
        return board_color

    def _orange_score_roi(self, roi_bgr: np.ndarray,
                          h_low=10, h_high=25, s_min=80, v_min=50) -> float:
        """
        Fraction of pixels in ROI that are 'orange' in HSV.
        Lower score => less orange.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return 1.0  # conservative
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        # hsv channels: H[0..180], S[0..255], V[0..255]
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        mask = (H >= h_low) & (H <= h_high) & (S >= s_min) & (V >= v_min)
        total = mask.size
        if total == 0:
            return 1.0
        return float(mask.sum()) / float(total)

    def score_orange_cells(self, cells, h_low=10, h_high=25, s_min=80, v_min=50):
        """
        Score a list of board cells by 'orange-ness'.
        cells: iterable of (r, c) indices, 0-based (row 0 = top, col 0 = left).
        Returns: dict {(r,c): score}, lower is less orange.
        """
        board_color = self._grab_warped_color()
        if board_color is None:
            return {tuple(rc): 1.0 for rc in cells}  # fallback high score

        scores = {}
        for (r, c) in cells:
            y0, y1, x0, x1 = self._cell_bounds(r, c)
            roi = board_color[y0:y1, x0:x1]
            scores[(r, c)] = self._orange_score_roi(roi, h_low, h_high, s_min, v_min)
        return scores

    def choose_least_orange(self, cells, h_low=10, h_high=25, s_min=80, v_min=50):
        """
        Given multiple candidate cells, return the one that is least orange.
        Returns (best_cell, best_score, all_scores_dict).
        """
        scores = self.score_orange_cells(cells, h_low, h_high, s_min, v_min)
        best_cell = min(scores, key=lambda k: scores[k]) if scores else None
        best_score = scores[best_cell] if best_cell is not None else None
        return best_cell, best_score, scores


    def _grab_warped_depth(self):
        # get one aligned frame
        frames = self.pipe.wait_for_frames()
        frames = self.align.process(frames)
        d = frames.get_depth_frame()
        if not d:
            return None
        # keep resolution: only spatial/temporal
        d = self.spat.process(d)
        d = self.temp.process(d)
        depth_m = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        # warp to board coordinates using color-based homography
        board_depth = cv2.warpPerspective(depth_m, self.Hwarp, (self.board_px, self.board_px),
                                          flags=cv2.INTER_NEAREST)
        return board_depth

    def get_occupancy(self, threshold: float = 0.10) -> np.ndarray:
        """
        Returns an (8,8) uint8 array where 1 = occupied (black blob / invalid depth),
        0 = empty. 'threshold' is the per-cell invalid-depth ratio cutoff.
        """
        board_depth = self._grab_warped_depth()
        if board_depth is None:
            return np.zeros((8,8), dtype=np.uint8)

        holes = (~np.isfinite(board_depth)) | (board_depth <= 0)

        occ = np.zeros((8,8), dtype=np.uint8)
        shift_px = int(self.shift_frac * self.cell)

        for r in range(8):
            for c in range(8):
                x0 = c*self.cell + self.inner_margin
                x1 = (c+1)*self.cell - self.inner_margin
                y0 = r*self.cell + self.inner_margin
                y1 = (r+1)*self.cell - self.inner_margin

                # --- vertical compensation ---
                if r == 4:
                    y0 = max(0, y0 + shift_px//2)
                    y1 = max(y0 + 1, y1 + shift_px//2)
                elif r >= 5:
                    y0 = max(0, y0 + shift_px + self.bottom_shift_extra)
                    y1 = max(y0 + 1, y1 + shift_px - self.bottom_shift_extra)

                # --- horizontal compensation for edge files ---
                if c <= 1:  # columns 0,1 (a,b) → shift right
                    x0 = x0 - shift_px // 2
                    x1 = x1 - shift_px // 2
                elif c >= 6:  # columns 6,7 (g,h) → shift left
                    x0 = x0 + shift_px // 2
                    x1 = x1 + shift_px // 2

                # --- clamp to image bounds ---
                # x0 = max(0, min(x0, self.board_px - 1))
                # x1 = max(1, min(x1, self.board_px))
                # y0 = max(0, min(y0, self.board_px - 1))
                # y1 = max(1, min(y1, self.board_px))

                # --- compute occupancy ---
                roi = holes[y0:y1, x0:x1]
                hole_ratio = roi.mean() if roi.size else 0.0
                occ[r, c] = 1 if hole_ratio >= float(threshold) else 0

        return occ

    def close(self):
        try:
            self.pipe.stop()
        except Exception:
            pass
