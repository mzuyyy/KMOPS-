from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import MagicMock, patch

import requests

from tools.kaggle_auth import authenticate, read


class KaggleAuthTests(TestCase):
    def test_expired_cached_token_is_refreshed_without_sdk_grace_period(self):
        api = MagicMock()
        api.build_kaggle_client.return_value = nullcontext(MagicMock())
        credentials = MagicMock()
        credentials._access_token_expiration = datetime.now(timezone.utc) - timedelta(minutes=1)
        with patch('tools.kaggle_auth.KaggleCredentials.load', return_value=credentials):
            authenticate(api)
        credentials.refresh_access_token.assert_called_once()
        api.authenticate.assert_called_once()

    def test_read_refreshes_once_when_sdk_wraps_401_in_value_error(self):
        api = MagicMock()
        cause = requests.HTTPError(response=MagicMock(status_code=401))
        wrapped = ValueError('Cannot access kernel')
        wrapped.__cause__ = cause
        method = MagicMock(side_effect=[wrapped, 'RUNNING'])
        with patch('tools.kaggle_auth.authenticate') as refresh:
            self.assertEqual(read(api, method, 'owner/slug'), 'RUNNING')
        self.assertEqual(method.call_count, 2)
        refresh.assert_any_call(api, force_refresh=True)

    def test_real_permission_error_is_not_retried(self):
        cause = requests.HTTPError(response=MagicMock(status_code=403))
        method = MagicMock(side_effect=cause)
        with patch('tools.kaggle_auth.authenticate'):
            with self.assertRaises(requests.HTTPError):
                read(MagicMock(), method, 'owner/slug')
        self.assertEqual(method.call_count, 1)
