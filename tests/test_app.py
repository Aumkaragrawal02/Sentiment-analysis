import pytest

from app import app as flask_app


@pytest.fixture
def client():
    flask_app.config['TESTING'] = True
    return flask_app.test_client()


def predict(client, text):
    return client.post('/predict', json={'review': text})


def test_home_page_loads(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b'Customer Sentiment Analysis' in response.data


def test_empty_review_is_rejected(client):
    response = predict(client, '')
    assert response.status_code == 400
    assert 'error' in response.get_json()


def test_missing_review_field_is_rejected(client):
    response = client.post('/predict', json={})
    assert response.status_code == 400


def test_symbols_only_is_rejected(client):
    response = predict(client, '!!!')
    assert response.status_code == 400


def test_positive_review(client):
    data = predict(client, 'Great tablet, I love it and it works perfectly').get_json()
    assert data['sentiment'] == 'positive'


def test_negative_review(client):
    data = predict(client, "Terrible, waste of money. It doesn't work").get_json()
    assert data['sentiment'] == 'negative'


def test_response_has_scores_and_words(client):
    data = predict(client, 'Excellent sound quality and very easy to set up').get_json()
    assert set(data['scores']) == {'negative', 'neutral', 'positive'}
    assert abs(sum(data['scores'].values()) - 100) < 1
    assert 0 <= data['confidence'] <= 100
    assert len(data['words']) > 0