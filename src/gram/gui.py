from __future__ import annotations

import base64
import math
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from gram.core.capture import CaptureError, CaptureResult, capture_client, save_capture
from gram.core.detection import DetectionError, MatchResult, detect_template
from gram.core.input import InputError, click_once
from gram.core.masking import (
    DEFAULT_PIXEL_TOLERANCE,
    MAX_MASK_SAMPLES,
    MIN_MASK_SAMPLES,
    MaskError,
    build_stability_mask,
    load_mask,
    mask_path_for_template,
    sample_dir_for_template,
)
from gram.core.windows import (
    WindowError,
    WindowInfo,
    enable_dpi_awareness,
    focus_window,
    list_windows,
)

APP_TITLE = "G.R.A.M. v0.1.1 테스트 도구"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "data" / "templates"
SCREENSHOT_DIR = PROJECT_ROOT / "data" / "screenshots"
MAX_PREVIEW_WIDTH = 1000
MAX_PREVIEW_HEIGHT = 560
MAX_CLICK_DRIFT_PIXELS = 5


def fit_dimensions(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int, float]:
    if width <= 0 or height <= 0:
        raise ValueError("이미지 크기는 양수여야 합니다.")
    scale = min(max_width / width, max_height / height, 1.0)
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


class GramTestApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1080x820")
        self.root.minsize(820, 650)

        self.windows: list[WindowInfo] = []
        self.capture: CaptureResult | None = None
        self.template_path: Path | None = None
        self.preview_scale = 1.0
        self.preview_size = (0, 0)
        self.photo: tk.PhotoImage | None = None
        self.drag_start: tuple[int, int] | None = None
        self.selection_id: int | None = None
        self.sample_bounds: tuple[int, int, int, int] | None = None
        self.mask_samples: list[np.ndarray] = []
        self.sample_capture_size: tuple[int, int] | None = None

        self.template_var = tk.StringVar()
        self.threshold_var = tk.StringVar(value="0.85")
        self.mask_tolerance_var = tk.StringVar(value=str(DEFAULT_PIXEL_TOLERANCE))
        self.mask_status_var = tk.StringVar(value="마스크 없음 · 단일 템플릿 탐지")
        self.status_var = tk.StringVar(value="창을 선택하고 ‘화면 캡처’를 누르세요.")

        self._build_ui()
        self.refresh_windows()

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill=tk.X)

        ttk.Label(controls, text="대상 창").grid(row=0, column=0, sticky=tk.W)
        self.window_combo = ttk.Combobox(controls, state="readonly", width=62)
        self.window_combo.grid(row=0, column=1, padx=6, sticky=tk.EW)
        ttk.Button(controls, text="새로고침", command=self.refresh_windows).grid(
            row=0, column=2, padx=3
        )
        ttk.Button(controls, text="화면 캡처", command=self.capture_window).grid(
            row=0, column=3, padx=3
        )

        ttk.Label(controls, text="템플릿").grid(row=1, column=0, pady=(8, 0), sticky=tk.W)
        ttk.Entry(controls, textvariable=self.template_var).grid(
            row=1, column=1, padx=6, pady=(8, 0), sticky=tk.EW
        )
        ttk.Button(controls, text="파일 선택", command=self.choose_template).grid(
            row=1, column=2, padx=3, pady=(8, 0)
        )

        threshold_frame = ttk.Frame(controls)
        threshold_frame.grid(row=1, column=3, padx=3, pady=(8, 0))
        ttk.Label(threshold_frame, text="임계값").pack(side=tk.LEFT)
        ttk.Spinbox(
            threshold_frame,
            from_=0.0,
            to=1.0,
            increment=0.01,
            width=6,
            textvariable=self.threshold_var,
        ).pack(side=tk.LEFT, padx=(4, 0))

        action_frame = ttk.Frame(controls)
        action_frame.grid(row=2, column=0, columnspan=4, pady=(10, 0), sticky=tk.W)
        ttk.Label(
            action_frame,
            text="캡처 화면에서 찾을 버튼을 마우스로 드래그하면 템플릿이 자동 저장됩니다.",
        ).pack(side=tk.LEFT)
        ttk.Button(action_frame, text="탐지만 테스트", command=self.test_detection).pack(
            side=tk.LEFT, padx=(16, 4)
        )
        ttk.Button(
            action_frame,
            text="안전한 1회 클릭",
            command=self.test_click,
        ).pack(side=tk.LEFT, padx=4)

        mask_frame = ttk.LabelFrame(controls, text="다중 샘플 배경 마스크", padding=6)
        mask_frame.grid(
            row=3, column=0, columnspan=4, pady=(10, 0), sticky=tk.EW
        )
        ttk.Label(
            mask_frame,
            text="첫 샘플 영역을 드래그한 뒤 배경이 바뀔 때마다 같은 영역을 추가하세요.",
        ).pack(side=tk.LEFT)
        ttk.Button(mask_frame, text="샘플 추가", command=self.add_mask_sample).pack(
            side=tk.LEFT, padx=(14, 4)
        )
        ttk.Button(mask_frame, text="마스크 생성", command=self.generate_mask).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Label(mask_frame, text="픽셀 오차").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Spinbox(
            mask_frame,
            from_=0,
            to=255,
            increment=1,
            width=5,
            textvariable=self.mask_tolerance_var,
        ).pack(side=tk.LEFT, padx=(4, 8))
        ttk.Label(mask_frame, textvariable=self.mask_status_var).pack(side=tk.LEFT)
        controls.columnconfigure(1, weight=1)

        ttk.Label(self.root, textvariable=self.status_var, padding=(10, 2)).pack(fill=tk.X)

        canvas_frame = ttk.Frame(self.root, padding=(10, 4))
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(
            canvas_frame,
            width=MAX_PREVIEW_WIDTH,
            height=MAX_PREVIEW_HEIGHT,
            background="#202020",
            highlightthickness=1,
            highlightbackground="#777777",
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._start_selection)
        self.canvas.bind("<B1-Motion>", self._drag_selection)
        self.canvas.bind("<ButtonRelease-1>", self._finish_selection)

        log_frame = ttk.LabelFrame(self.root, text="실행 로그", padding=6)
        log_frame.pack(fill=tk.X, padx=10, pady=(4, 10))
        self.log_text = tk.Text(log_frame, height=7, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.X)

    def refresh_windows(self) -> None:
        previous_hwnd = self._selected_hwnd_or_none()
        try:
            self.windows = [window for window in list_windows() if window.title != APP_TITLE]
        except WindowError as exc:
            self._show_error(str(exc))
            return

        values = [f"[{window.hwnd:#x}] {window.title}" for window in self.windows]
        self.window_combo["values"] = values
        selected_index = 0
        if previous_hwnd is not None:
            for index, window in enumerate(self.windows):
                if window.hwnd == previous_hwnd:
                    selected_index = index
                    break
        if values:
            self.window_combo.current(selected_index)
            self._log(f"실행 중인 창 {len(values)}개를 조회했습니다.")
        else:
            self.window_combo.set("")
            self._log("선택 가능한 창이 없습니다.")

    def choose_template(self) -> None:
        path = filedialog.askopenfilename(
            title="테스트 UI 템플릿 선택",
            initialdir=TEMPLATE_DIR,
            filetypes=(("PNG 이미지", "*.png"), ("이미지", "*.jpg;*.jpeg;*.bmp")),
        )
        if path:
            self._select_template_path(Path(path), reset_samples=True)

    def capture_window(self) -> None:
        try:
            capture = self._capture_selected(save=True)
            self._display_capture(capture)
        except (WindowError, CaptureError) as exc:
            self._show_error(str(exc))
            return
        self.capture = capture
        self.status_var.set("캡처 완료. 찾을 UI를 마우스로 드래그하세요.")

    def test_detection(self) -> None:
        try:
            capture, match, threshold = self._detect_current()
        except (WindowError, CaptureError, DetectionError, InputError) as exc:
            self._show_error(str(exc))
            return

        self.capture = capture
        passed = match.confidence >= threshold
        try:
            self._display_capture(capture, match=match, passed=passed)
        except CaptureError as exc:
            self._show_error(str(exc))
            return
        if passed:
            message = (
                f"탐지 성공: 신뢰도 {match.confidence:.4f}, "
                f"창 내부 중심 좌표 {match.center}"
            )
        else:
            message = (
                f"탐지 실패: 신뢰도 {match.confidence:.4f} < 임계값 {threshold:.4f}"
            )
        self.status_var.set(message)
        self._log(message)

    def add_mask_sample(self) -> None:
        if self.sample_bounds is None or not self.mask_samples:
            self._show_error("먼저 캡처 화면에서 마스크를 만들 UI 영역을 드래그하세요.")
            return
        if len(self.mask_samples) >= MAX_MASK_SAMPLES:
            self._show_error(f"샘플은 최대 {MAX_MASK_SAMPLES}개까지 수집할 수 있습니다.")
            return

        try:
            capture = self._capture_selected(save=True)
            image_size = capture.image.shape[:2]
            if image_size != self.sample_capture_size:
                raise MaskError(
                    "첫 샘플 이후 창의 클라이언트 크기가 바뀌었습니다. "
                    "같은 창 크기와 DPI 배율로 다시 수집하세요."
                )
            sample = self._crop_sample(capture.image)
            if sample.shape != self.mask_samples[0].shape:
                raise MaskError("추가 샘플의 선택 영역 크기가 첫 샘플과 다릅니다.")
            template_path = self._get_template_path()
            sample_number = len(self.mask_samples) + 1
            sample_path = save_capture(
                sample,
                sample_dir_for_template(template_path)
                / f"sample_{sample_number:02d}.png",
            )
        except (WindowError, CaptureError, DetectionError, MaskError) as exc:
            self._show_error(str(exc))
            return

        self.capture = capture
        self.mask_samples.append(sample)
        self._display_capture(capture, selection=self.sample_bounds)
        self._update_mask_status()
        message = (
            f"마스크 샘플 {sample_number}/{MAX_MASK_SAMPLES} 저장: {sample_path.name}"
        )
        self.status_var.set(message)
        self._log(message)

    def generate_mask(self) -> None:
        if len(self.mask_samples) < MIN_MASK_SAMPLES:
            self._show_error(
                f"마스크 생성에는 최소 {MIN_MASK_SAMPLES}개 샘플이 필요합니다. "
                f"현재 {len(self.mask_samples)}개입니다."
            )
            return
        try:
            tolerance = self._get_mask_tolerance()
            result = build_stability_mask(
                self.mask_samples,
                pixel_tolerance=tolerance,
            )
            template_path = self._get_template_path()
            mask_path = save_capture(
                result.mask,
                mask_path_for_template(template_path),
            )
            self._display_mask_preview(result.mask)
        except (CaptureError, DetectionError, MaskError) as exc:
            self._show_error(str(exc))
            return

        self._update_mask_status(result.valid_ratio)
        message = (
            f"마스크 생성 완료: {mask_path.name}, 샘플={result.sample_count}, "
            f"유효 픽셀={result.valid_pixels}/{result.total_pixels} "
            f"({result.valid_ratio:.2%})"
        )
        self.status_var.set(message)
        self._log(message)

    def test_click(self) -> None:
        if not messagebox.askyesno(
            "안전한 1회 클릭",
            "구매·재화 소비·전투 시작 버튼이 아닌지 확인했습니까?\n\n"
            "현재 템플릿을 다시 탐지한 뒤 정확히 한 번만 클릭합니다.",
            icon="warning",
        ):
            return

        try:
            first_capture, first_match, threshold = self._detect_current()
            if first_match.confidence < threshold:
                raise InputError(
                    f"탐지 신뢰도 {first_match.confidence:.4f}가 "
                    f"임계값 {threshold:.4f}보다 낮습니다."
                )
            verification_capture = self._capture_selected(save=False)
            if verification_capture.bounds != first_capture.bounds:
                raise InputError("탐지 후 창 위치 또는 크기가 바뀌었습니다.")
            template_path = self._get_template_path()
            verification_match = detect_template(
                verification_capture.image, template_path
            )
            if verification_match.confidence < threshold:
                raise InputError("클릭 직전 UI 재검증에 실패했습니다.")
            drift_x = abs(verification_match.center[0] - first_match.center[0])
            drift_y = abs(verification_match.center[1] - first_match.center[1])
            if max(drift_x, drift_y) > MAX_CLICK_DRIFT_PIXELS:
                raise InputError("클릭 직전 UI 위치가 바뀌었습니다.")
            point = click_once(
                self._selected_window().hwnd,
                verification_match.center,
                expected_bounds=verification_capture.bounds,
            )
        except (WindowError, CaptureError, DetectionError, InputError) as exc:
            self._restore_gui()
            self._show_error(f"클릭하지 않았습니다: {exc}")
            return

        message = (
            f"1회 클릭 완료: 신뢰도 {verification_match.confidence:.4f}, "
            f"화면 좌표 {point}"
        )
        self.status_var.set(message)
        self._log(message)
        self.root.after(1000, self._restore_gui)

    def _detect_current(self) -> tuple[CaptureResult, MatchResult, float]:
        template_path = self._get_template_path()
        threshold = self._get_threshold()
        capture = self._capture_selected(save=True)
        match = detect_template(capture.image, template_path)
        mask_details = ""
        if match.mask_name is not None and match.mask_valid_ratio is not None:
            mask_details = (
                f", 마스크={match.mask_name}, "
                f"유효 비율={match.mask_valid_ratio:.2%}"
            )
        self._log(
            f"UI 탐지: {match.template_name}, 신뢰도={match.confidence:.4f}, "
            f"영역=({match.left}, {match.top}, {match.width}x{match.height})"
            f"{mask_details}"
        )
        return capture, match, threshold

    def _capture_selected(self, save: bool) -> CaptureResult:
        window = self._selected_window()
        try:
            focus_window(window.hwnd)
            capture = capture_client(window.hwnd)
            if save:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = save_capture(
                    capture.image,
                    SCREENSHOT_DIR / f"capture_{timestamp}.png",
                )
                self._log(
                    f"화면 캡처: {window.title}, "
                    f"{capture.bounds.width}x{capture.bounds.height}, 저장={path}"
                )
            return capture
        finally:
            self._restore_gui()

    def _display_capture(
        self,
        capture: CaptureResult,
        match: MatchResult | None = None,
        passed: bool = True,
        selection: tuple[int, int, int, int] | None = None,
    ) -> None:
        image = capture.image.copy()
        if match is not None:
            color = (0, 220, 0) if passed else (0, 0, 255)
            cv2.rectangle(
                image,
                (match.left, match.top),
                (match.left + match.width, match.top + match.height),
                color,
                3,
            )
            cv2.drawMarker(
                image,
                match.center,
                color,
                markerType=cv2.MARKER_CROSS,
                markerSize=24,
                thickness=2,
            )
        if selection is not None:
            left, top, right, bottom = selection
            cv2.rectangle(image, (left, top), (right, bottom), (255, 215, 0), 2)

        height, width = image.shape[:2]
        display_width, display_height, scale = fit_dimensions(
            width,
            height,
            MAX_PREVIEW_WIDTH,
            MAX_PREVIEW_HEIGHT,
        )
        if scale != 1.0:
            image = cv2.resize(
                image,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise CaptureError("미리보기 이미지를 만들지 못했습니다.")
        data = base64.b64encode(encoded.tobytes()).decode("ascii")
        self.photo = tk.PhotoImage(data=data)
        self.preview_scale = scale
        self.preview_size = (display_width, display_height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, display_width, display_height))

    def _start_selection(self, event: tk.Event) -> None:
        if self.capture is None or not self._inside_preview(event.x, event.y):
            return
        self.drag_start = (event.x, event.y)
        if self.selection_id is not None:
            self.canvas.delete(self.selection_id)
        self.selection_id = self.canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#00d7ff",
            width=2,
        )

    def _drag_selection(self, event: tk.Event) -> None:
        if self.drag_start is None or self.selection_id is None:
            return
        x = min(max(event.x, 0), self.preview_size[0] - 1)
        y = min(max(event.y, 0), self.preview_size[1] - 1)
        self.canvas.coords(
            self.selection_id,
            self.drag_start[0],
            self.drag_start[1],
            x,
            y,
        )

    def _finish_selection(self, event: tk.Event) -> None:
        if self.drag_start is None or self.capture is None:
            return
        end_x = min(max(event.x, 0), self.preview_size[0] - 1)
        end_y = min(max(event.y, 0), self.preview_size[1] - 1)
        start_x, start_y = self.drag_start
        self.drag_start = None

        left = math.floor(min(start_x, end_x) / self.preview_scale)
        top = math.floor(min(start_y, end_y) / self.preview_scale)
        right = math.ceil((max(start_x, end_x) + 1) / self.preview_scale)
        bottom = math.ceil((max(start_y, end_y) + 1) / self.preview_scale)
        image_height, image_width = self.capture.image.shape[:2]
        right = min(right, image_width)
        bottom = min(bottom, image_height)
        if right - left < 5 or bottom - top < 5:
            self._show_error("템플릿 영역을 조금 더 크게 선택하세요.")
            return

        template = self.capture.image[top:bottom, left:right].copy()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        try:
            path = save_capture(
                template,
                TEMPLATE_DIR / f"template_{timestamp}.png",
            )
        except CaptureError as exc:
            self._show_error(str(exc))
            return
        self.sample_bounds = (left, top, right, bottom)
        self.sample_capture_size = self.capture.image.shape[:2]
        self.mask_samples = [template]
        try:
            first_sample_path = save_capture(
                template,
                sample_dir_for_template(path) / "sample_01.png",
            )
        except CaptureError as exc:
            self._show_error(str(exc))
            return
        self._select_template_path(path, reset_samples=False)
        self._display_capture(self.capture, selection=self.sample_bounds)
        self.status_var.set(f"템플릿 저장 완료: {path.name} · 마스크 샘플 1개")
        self._log(
            f"템플릿 저장: {path}, 영역=({left}, {top}, {right-left}x{bottom-top}), "
            f"첫 샘플={first_sample_path}"
        )

    def _selected_window(self) -> WindowInfo:
        index = self.window_combo.current()
        if index < 0 or index >= len(self.windows):
            raise WindowError("먼저 대상 창을 선택하세요.")
        return self.windows[index]

    def _selected_hwnd_or_none(self) -> int | None:
        index = getattr(self, "window_combo", None)
        if index is None:
            return None
        selected_index = self.window_combo.current()
        if 0 <= selected_index < len(self.windows):
            return self.windows[selected_index].hwnd
        return None

    def _get_template_path(self) -> Path:
        raw_path = self.template_var.get().strip()
        if not raw_path:
            raise DetectionError(
                "캡처 화면에서 UI를 드래그하거나 템플릿 파일을 선택하세요."
            )
        path = Path(raw_path)
        if not path.is_file():
            raise DetectionError(f"템플릿 파일을 찾을 수 없습니다: {path}")
        self.template_path = path
        return path

    def _get_threshold(self) -> float:
        try:
            threshold = float(self.threshold_var.get())
        except ValueError as exc:
            raise DetectionError("임계값은 숫자여야 합니다.") from exc
        if not 0.0 <= threshold <= 1.0:
            raise DetectionError("임계값은 0.0에서 1.0 사이여야 합니다.")
        return threshold

    def _get_mask_tolerance(self) -> int:
        try:
            tolerance = int(self.mask_tolerance_var.get())
        except ValueError as exc:
            raise MaskError("픽셀 오차는 정수여야 합니다.") from exc
        if not 0 <= tolerance <= 255:
            raise MaskError("픽셀 오차는 0~255 사이여야 합니다.")
        return tolerance

    def _select_template_path(self, path: Path, *, reset_samples: bool) -> None:
        self.template_path = path
        self.template_var.set(str(path))
        if reset_samples:
            self.sample_bounds = None
            self.sample_capture_size = None
            self.mask_samples = []
        self._update_mask_status()
        self.status_var.set(f"템플릿 선택: {path.name}")
        self._log(f"템플릿을 선택했습니다: {path}")

    def _update_mask_status(self, valid_ratio: float | None = None) -> None:
        template_path = self.template_path
        if template_path is not None:
            mask_path = mask_path_for_template(template_path)
            if mask_path.is_file():
                if valid_ratio is None:
                    try:
                        mask = load_mask(mask_path)
                        valid_ratio = float(np.count_nonzero(mask)) / mask.size
                    except MaskError:
                        valid_ratio = None
                ratio_text = (
                    f" · 유효 {valid_ratio:.2%}" if valid_ratio is not None else ""
                )
                self.mask_status_var.set(f"마스크 사용{ratio_text}")
                return
        sample_text = f" · 샘플 {len(self.mask_samples)}/{MAX_MASK_SAMPLES}"
        self.mask_status_var.set(f"마스크 없음{sample_text}")

    def _crop_sample(self, image: np.ndarray) -> np.ndarray:
        if self.sample_bounds is None:
            raise MaskError("샘플 선택 영역이 없습니다.")
        left, top, right, bottom = self.sample_bounds
        image_height, image_width = image.shape[:2]
        if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
            raise MaskError("샘플 선택 영역이 현재 캡처 범위를 벗어났습니다.")
        return image[top:bottom, left:right].copy()

    def _display_mask_preview(self, mask: np.ndarray) -> None:
        if self.capture is None or self.sample_bounds is None:
            raise MaskError("마스크를 표시할 원본 캡처가 없습니다.")
        left, top, right, bottom = self.sample_bounds
        if mask.shape != (bottom - top, right - left):
            raise MaskError("마스크 미리보기 크기가 선택 영역과 다릅니다.")
        preview = self.capture.image.copy()
        region = preview[top:bottom, left:right]
        inactive = mask == 0
        active = mask > 0
        region[inactive] = (region[inactive].astype(np.float32) * 0.18).astype(np.uint8)
        green = np.zeros_like(region)
        green[:, :] = (0, 255, 0)
        region[active] = cv2.addWeighted(region, 0.45, green, 0.55, 0)[active]
        preview_capture = CaptureResult(image=preview, bounds=self.capture.bounds)
        self._display_capture(preview_capture, selection=self.sample_bounds)

    def _inside_preview(self, x: int, y: int) -> bool:
        return 0 <= x < self.preview_size[0] and 0 <= y < self.preview_size[1]

    def _restore_gui(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.root.update_idletasks()

    def _show_error(self, message: str) -> None:
        self.status_var.set(message)
        self._log(f"오류: {message}")
        messagebox.showerror("G.R.A.M.", message)

    def _log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"{timestamp} | {message}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)


def main() -> None:
    enable_dpi_awareness()
    root = tk.Tk()
    GramTestApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
