from tests.env._docker_fixtures import (  # noqa: F401 - fixtures
    _envgate_session_leftover_check,
    images,
    labels,
    run_id,
    skip_docker_items_without_docker,
)


def pytest_collection_modifyitems(config, items):
    skip_docker_items_without_docker(items)
