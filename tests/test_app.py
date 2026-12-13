import pytest
import io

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
    
# ---------- batch analysis ----------#

def batch(client, **data):
    return client.post('/batch/analyze', data=data, content_type='multipart/form-data')


def csv_upload(content, name='reviews.csv'):
    return {'file': (io.BytesIO(content.encode('utf-8')), name)}


def test_batch_page_loads(client):
    response = client.get('/batch')
    assert response.status_code == 200
    assert b'Analyze many reviews at once' in response.data


def test_batch_pasted_reviews(client):
    text = 'Great tablet love it\nTerrible waste of money\n\nIt is ok'
    data = batch(client, text=text).get_json()
    assert data['total'] == 3
    assert sum(data['counts'].values()) == 3
    assert abs(sum(data['percents'].values()) - 100) < 0.5
    assert len(data['rows']) == 3


def test_batch_csv_finds_review_column(client):
    content = 'id,review_title,review_text\n1,Nice,Great tablet I love it\n2,Bad,Terrible waste of money\n'
    data = batch(client, **csv_upload(content)).get_json()
    assert data['column'] == 'review_text'
    assert data['columns'] == ['id', 'review_title', 'review_text']
    assert data['total'] == 2


def test_batch_csv_column_can_be_chosen(client):
    content = 'id,review_title,review_text\n1,Great,Great tablet I love it\n2,Terrible,Terrible waste of money\n'
    data = batch(client, column='review_title', **csv_upload(content)).get_json()
    assert data['column'] == 'review_title'


def test_batch_skips_reviews_without_usable_words(client):
    data = batch(client, text='Great tablet\n!!!\nTerrible waste of money').get_json()
    assert data['total'] == 2
    assert data['skipped'] == 1


def test_batch_rejects_empty_request(client):
    response = batch(client)
    assert response.status_code == 400
    assert 'error' in response.get_json()


def test_batch_rejects_empty_file(client):
    response = batch(client, **csv_upload(''))
    assert response.status_code == 400


def test_batch_rejects_wrong_file_type(client):
    response = batch(client, **csv_upload('a,b', name='reviews.pdf'))
    assert response.status_code == 400


def test_batch_limits_number_of_reviews(client):
    content = 'review\n' + '\n'.join(['good tablet'] * 5100)
    data = batch(client, **csv_upload(content)).get_json()
    assert data['total'] == 5000
    assert '5,000' in data['note']


def test_batch_rejects_oversized_file(client):
    content = 'review\n' + 'x' * (3 * 1024 * 1024)
    response = batch(client, **csv_upload(content))
    assert response.status_code == 413
    
def test_stylesheet_is_served(client):
    response = client.get('/static/style.css')
    assert response.status_code == 200
    assert b'.hero' in response.data