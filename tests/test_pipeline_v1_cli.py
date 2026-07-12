import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.run_pipeline_v1 import main


def test_v1_cli_outputs_standard_pipeline_json(tmp_path: Path, capsys):
    image_path = tmp_path / "ir_r1_base_air_000001.png"
    image = np.zeros((512, 640), dtype=np.uint8)
    image[180:280, 250:370] = 255
    Image.fromarray(image).save(image_path)
    output_path = tmp_path / "result.json"

    code = main([
        "--image",
        str(image_path),
        "--class-count",
        "4",
        "--output-json",
        str(output_path),
    ])

    payload = json.loads(capsys.readouterr().out)
    saved_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert code == 0
    assert payload == saved_payload
    assert payload["contract_version"] == "1.0"
    assert payload["scene"]["sensor_type"] == "IR"
    assert payload["requested_detector_id"] == "det_ir"
    assert payload["resolved_detector_id"] == "det_ir"
