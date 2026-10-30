"""Downloads ECG200 (UCR archive; Olszewski, 2001) from a public GitHub mirror into DATA."""
import os, urllib.request
from config import DATA
BASE_URL = 'https://raw.githubusercontent.com/johnpaparrizos/GRAIL/master/tests/'
for f in ['ECG200_TRAIN', 'ECG200_TEST']:
    dest = os.path.join(DATA, f)
    if not (os.path.exists(dest) and os.path.getsize(dest) > 1000):
        print('downloading', BASE_URL + f); urllib.request.urlretrieve(BASE_URL + f, dest)
print('ECG200 in', DATA)
