import pytest

pytest.importorskip('flask')

from backend import api


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, 'model', None)
    monkeypatch.setattr(api, 'scaler', None)
    monkeypatch.setattr(
        api,
        'extract_features',
        lambda url, scrape=True: {
            'URLLength': 22,
            'DomainLength': 10,
            'IsDomainIP': 0,
            'TLDLength': 3,
            'NoOfSubDomain': 0,
            'HasObfuscation': 0,
            'NoOfObfuscatedChar': 0,
            'NoOfLettersInURL': 17,
            'NoOfDegitsInURL': 0,
            'NoOfEqualsInURL': 0,
            'NoOfQMarkInURL': 0,
            'NoOfAmpersandInURL': 0,
            'NoOfOtherSpecialCharsInURL': 0,
            'SpacialCharRatioInURL': 0.0,
            'IsHTTPS': 1,
            'NoOfImage': 0,
            'NoOfCSS': 0,
            'NoOfJS': 0,
            'NoOfSelfRef': 0,
            'NoOfExternalRef': 0,
            'HasPasswordField': 0,
            'HasHiddenFields': 0,
            'HasSubmitButton': 0,
            'HasFavicon': 0,
            'Bank': 0,
            'Pay': 0,
            'Crypto': 0,
        }
    )

    with api.app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get('/health')

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['version']
    assert payload['feature_count'] == 27


def test_features_rejects_invalid_url(client):
    response = client.get('/features?url=not a url')

    assert response.status_code == 400
    payload = response.get_json()
    assert payload['error'] == 'invalid url'


def test_features_returns_prediction_shape(client):
    response = client.get('/features?url=https://google.com')

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['used'] == 'heuristic'
    assert payload['prediction_label'] in {'phishing', 'legitimate'}
    assert 'features' in payload
