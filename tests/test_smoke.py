import inference_platform


def test_package_importable() -> None:
    assert inference_platform.__version__ == "0.1.0"
