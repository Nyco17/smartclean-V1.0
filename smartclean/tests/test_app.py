import io

import pytest

from app.app import app


@pytest.fixture
def client():
    app.config.update(TESTING=True)
    return app.test_client()


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "SMARTCLEAN" in response.get_data(as_text=True)


def test_missing_photo(client):
    response = client.post("/", data={"photo": (io.BytesIO(b""), "")})
    assert response.status_code == 200


def test_rejects_unsupported_format(client):
    response = client.post("/", data={"photo": (io.BytesIO(b"not an image"), "test.txt")})
    assert response.status_code == 200
    assert "Format non pris en charge" in response.get_data(as_text=True)
