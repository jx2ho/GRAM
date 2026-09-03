from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from gram.core.capture import CaptureError, capture_client, save_capture
from gram.core.detection import DetectionError, detect_template
from gram.core.input import InputError, click_once, resolve_screen_point
from gram.core.logging import configure_logging
from gram.core.windows import (
    WindowError,
    WindowInfo,
    enable_dpi_awareness,
    focus_window,
    list_windows,
)

LOGGER = logging.getLogger("gram.mvp")
MAX_CLICK_DRIFT_PIXELS = 5


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gram",
        description="G.R.A.M. v0.1.1 - 단일/마스크 UI 템플릿 탐지 도구",
    )
    parser.add_argument("--list", action="store_true", help="실행 중인 창 목록만 출력")
    parser.add_argument("--hwnd", type=_parse_hwnd, help="선택할 창 핸들(10진수 또는 0x...) ")
    parser.add_argument("--template", type=Path, help="등록할 테스트 UI 이미지 경로")
    parser.add_argument(
        "--mask",
        type=Path,
        help="템플릿 마스크 경로 (생략하면 같은 이름의 .mask.png 자동 사용)",
    )
    parser.add_argument(
        "--threshold",
        type=_threshold,
        default=0.85,
        help="탐지 신뢰도 임계값 (기본값: 0.85)",
    )
    parser.add_argument("--offset-x", type=int, default=0, help="중심점 기준 X 클릭 오프셋")
    parser.add_argument("--offset-y", type=int, default=0, help="중심점 기준 Y 클릭 오프셋")
    parser.add_argument(
        "--output",
        type=Path,
        help="캡처 저장 경로 (기본값: data/screenshots/capture_시각.png)",
    )
    parser.add_argument(
        "--click",
        action="store_true",
        help="탐지 위치를 실제로 1회 클릭 (생략하면 dry-run)",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def _parse_hwnd(value: str) -> int:
    try:
        hwnd = int(value, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("창 핸들은 10진수 또는 0x 형식이어야 합니다.") from exc
    if hwnd <= 0:
        raise argparse.ArgumentTypeError("창 핸들은 양수여야 합니다.")
    return hwnd


def _threshold(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("임계값은 숫자여야 합니다.") from exc
    if not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError("임계값은 0.0에서 1.0 사이여야 합니다.")
    return threshold


def _print_windows(windows: list[WindowInfo]) -> None:
    if not windows:
        print("선택 가능한 창이 없습니다.")
        return
    print("\n실행 중인 창:")
    for index, window in enumerate(windows, start=1):
        print(f"  {index:>2}. [{window.hwnd:#x}] {window.title}")


def _select_window(windows: list[WindowInfo], hwnd: int | None) -> WindowInfo:
    if not windows:
        raise WindowError("선택 가능한 실행 중인 창이 없습니다.")
    if hwnd is not None:
        for window in windows:
            if window.hwnd == hwnd:
                return window
        raise WindowError(f"목록에서 창 핸들을 찾을 수 없습니다: {hwnd:#x}")

    _print_windows(windows)
    try:
        selected = input("선택할 창 번호: ").strip()
        index = int(selected) - 1
        return windows[index]
    except (ValueError, IndexError, EOFError) as exc:
        raise WindowError("올바른 창 번호를 선택하지 않았습니다.") from exc


def _default_output() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data") / "screenshots" / f"capture_{timestamp}.png"


def run(args: argparse.Namespace) -> int:
    enable_dpi_awareness()
    windows = list_windows()
    if args.list:
        _print_windows(windows)
        return 0
    if args.template is None:
        raise DetectionError("--template로 테스트 UI 이미지를 지정해야 합니다.")

    selected = _select_window(windows, args.hwnd)
    LOGGER.info("단계=창 선택 | 제목=%r | hwnd=%#x", selected.title, selected.hwnd)

    focus_window(selected.hwnd)
    capture = capture_client(selected.hwnd)
    output_path = save_capture(capture.image, args.output or _default_output())
    LOGGER.info(
        "단계=화면 캡처 | 영역=(%d,%d,%dx%d) | 저장=%s",
        capture.bounds.left,
        capture.bounds.top,
        capture.bounds.width,
        capture.bounds.height,
        output_path,
    )

    match = detect_template(capture.image, args.template, args.mask)
    mask_details = ""
    if match.mask_name is not None and match.mask_valid_ratio is not None:
        mask_details = (
            f" | 마스크={match.mask_name} | 유효 비율={match.mask_valid_ratio:.2%}"
        )
    LOGGER.info(
        "단계=UI 탐지 | UI=%s | 신뢰도=%.4f | 영역=(%d,%d,%dx%d)%s",
        match.template_name,
        match.confidence,
        match.left,
        match.top,
        match.width,
        match.height,
        mask_details,
    )
    if match.confidence < args.threshold:
        LOGGER.error(
            "결과=실패 | 원인=신뢰도 미달 | 신뢰도=%.4f | 임계값=%.4f | 클릭=중단",
            match.confidence,
            args.threshold,
        )
        return 2

    offset = (args.offset_x, args.offset_y)
    preview_point = resolve_screen_point(capture.bounds, match.center, offset)
    if not args.click:
        LOGGER.info(
            "결과=성공 | 모드=dry-run | 창 내부 좌표=%s | 화면 좌표=%s | 클릭=실행 안 함",
            (match.center[0] + offset[0], match.center[1] + offset[1]),
            preview_point,
        )
        return 0

    verification_capture = capture_client(selected.hwnd)
    if verification_capture.bounds != capture.bounds:
        raise InputError("탐지 후 창 위치 또는 크기가 바뀌어 클릭을 중단했습니다.")
    verification_match = detect_template(
        verification_capture.image, args.template, args.mask
    )
    if verification_match.confidence < args.threshold:
        raise InputError(
            "클릭 직전 재검증에서 UI 탐지 신뢰도가 임계값보다 낮아졌습니다."
        )
    drift_x = abs(verification_match.center[0] - match.center[0])
    drift_y = abs(verification_match.center[1] - match.center[1])
    if max(drift_x, drift_y) > MAX_CLICK_DRIFT_PIXELS:
        raise InputError(
            "클릭 직전 재검증에서 UI 위치가 바뀌어 클릭을 중단했습니다."
        )
    LOGGER.info(
        "단계=클릭 전 재검증 | 신뢰도=%.4f | 위치 변화=(%d,%d)",
        verification_match.confidence,
        drift_x,
        drift_y,
    )
    screen_point = click_once(
        selected.hwnd,
        verification_match.center,
        offset,
        expected_bounds=capture.bounds,
    )
    LOGGER.info(
        "결과=성공 | 모드=실제 클릭 | 창 내부 좌표=%s | 화면 좌표=%s | 클릭=1회",
        (
            verification_match.center[0] + offset[0],
            verification_match.center[1] + offset[1],
        ),
        screen_point,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (WindowError, CaptureError, DetectionError, InputError) as exc:
        LOGGER.error("결과=실패 | 원인=%s", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.warning("사용자 요청으로 중단했습니다.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
