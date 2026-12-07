"""Keep long-running Kaggle API sessions authenticated without exposing tokens."""
from datetime import datetime, timedelta, timezone

from kagglesdk.kaggle_creds import KaggleCredentials


def refresh_oauth(api, force_refresh=False):
    # Kaggle SDK currently refreshes 30 minutes *after* expiration. Refresh
    # ahead of expiry instead, then update the API's in-memory bearer token.
    with api.build_kaggle_client() as client:
        credentials = KaggleCredentials.load(client=client)
        if credentials:
            expiry = credentials._access_token_expiration
            if force_refresh or not expiry or expiry <= datetime.now(timezone.utc) + timedelta(minutes=2):
                credentials.refresh_access_token()


def authenticate(api, force_refresh=False):
    refresh_oauth(api, force_refresh)
    api.authenticate()


def read(api, method, *args, **kwargs):
    """Retry a read once after an expired bearer token; never retry a push."""
    authenticate(api)
    try:
        return method(*args, **kwargs)
    except Exception as error:
        cause = error
        while cause is not None:
            if getattr(getattr(cause, 'response', None), 'status_code', None) == 401:
                authenticate(api, force_refresh=True)
                return method(*args, **kwargs)
            cause = cause.__cause__ or cause.__context__
        raise


if __name__ == '__main__':
    from kaggle.api.kaggle_api_extended import KaggleApi
    refresh_oauth(KaggleApi())
