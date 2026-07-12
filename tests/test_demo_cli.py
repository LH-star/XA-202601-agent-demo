import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.run_demo import main


def test_demo_cli_outputs_json_and_visualization(tmp_path: Path, capsys):
    image_path = tmp_path / "sar_r1_base_sea_000001.png"
    image = np.zeros((512, 640), dtype=np.uint8)
    image[100:220, 200:300] = 230
    Image.fromarray(image).save(image_path)
    classes = tmp_path / "classes.txt"
    classes.write_text("soldier\nsmall_aircraft\nwarship\ntank\n", encoding="utf-8")
    output = tmp_path / "result.png"

    code = main([
        "--image", str(image_path),
        "--classes", str(classes),
        "--output", str(output),
    ])

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["result"]["contract_version"] == "1.0"
    assert payload["result"]["scene"]["sensor_type"] == "SAR"
    assert payload["result"]["scene"]["scene_label"] == "sea"
    assert output.is_file()
