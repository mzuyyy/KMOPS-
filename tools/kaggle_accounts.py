"""Local Kaggle account rotation for FAT training.

The two accounts are ``mzuyyy`` and ``duymaingoc``. ``maingocduy`` is the same
stored account as ``duymaingoc``. Tokens stay under ``~/.kaggle/accounts``.
"""
import os
from pathlib import Path

ACCOUNTS = ('mzuyyy', 'duymaingoc')
ALIASES = {'maingocduy': 'duymaingoc'}
ACCOUNT_DIR = Path.home() / '.kaggle' / 'accounts'


def canonical(name):
    name = ALIASES.get(name, name)
    if name not in ACCOUNTS:
        raise ValueError(f'Unknown Kaggle training account: {name}')
    return name


def other_account(name):
    name = canonical(name)
    return 'duymaingoc' if name == 'mzuyyy' else 'mzuyyy'


def token_file(name):
    return ACCOUNT_DIR / f'{canonical(name)}.access_token'


def _refresh_duymaingoc_token():
    from kagglesdk.kaggle_client import KaggleClient
    from kagglesdk.kaggle_creds import KaggleCredentials

    cred_path = ACCOUNT_DIR / 'duymaingoc.credentials.json'
    dest = token_file('duymaingoc')
    with KaggleClient() as client:
        creds = KaggleCredentials.load(client=client, file_path=str(cred_path))
        if creds is None:
            raise RuntimeError(f'Missing Kaggle credentials: {cred_path}')

        def save(file_path=str(cred_path)):
            KaggleCredentials.save(creds, file_path)

        creds.save = save
        token = creds.get_access_token()
    if not token:
        raise RuntimeError('Could not refresh the duymaingoc access token')
    dest.write_text(token.strip() + '\n')
    dest.chmod(0o600)
    return dest


def activate(name):
    """Point this process at ``name`` for every later Kaggle API call."""
    name = canonical(name)
    path = _refresh_duymaingoc_token() if name == 'duymaingoc' else token_file(name)
    if not path.exists():
        raise RuntimeError(f'Missing access token for {name}: {path}')
    os.environ['KAGGLE_API_TOKEN'] = str(path)
    return name
