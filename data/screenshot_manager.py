from datetime import datetime
from pathlib import Path

import pygame as pg


class ScreenshotManager:
    """Save clean window frames without replacing an existing capture."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

    def capture(self, surface, prefix="mario"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        stem = f"{Path(prefix).name}_{stamp}"
        index = 0
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            while True:
                suffix = f"_{index}" if index else ""
                path = self.output_dir / f"{stem}{suffix}.png"
                try:
                    with path.open("xb") as output:
                        pg.image.save(surface, output, path.name)
                except FileExistsError:
                    index += 1
                    continue
                except (OSError, pg.error, TypeError):
                    path.unlink(missing_ok=True)
                    raise
                return True, f"截图已保存  {path.name}", str(path)
        except (OSError, pg.error, TypeError) as exc:
            return False, f"截图保存失败  {exc}", None
