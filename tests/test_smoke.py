import statebench


def test_package_imports_and_has_version():
    assert statebench.__version__.count(".") == 2
