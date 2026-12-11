"""Read-only verification of the instructor's exact five-file release."""
import hashlib
from pathlib import Path
import tarfile

ARCHIVE_SHA256 = '261cfdabd44afb909d8901828b94cf36db66651fb43f18a10dcc7fda30ac342a'
FILE_PAIRS = {
    'stack_master/config/SIM/sim.yaml': 'install/stack_master/share/stack_master/config/SIM/sim.yaml',
    'utilities/nodes/race_manager/config/race_manager_params.yaml':
        'install/race_manager/share/race_manager/config/race_manager_params.yaml',
    **{f'utilities/nodes/race_manager/race_manager/{name}.py':
       f'install/race_manager/lib/python3.10/site-packages/race_manager/{name}.py'
       for name in ('obstacle_spawner','report','scorer')},
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_release(archive, stack):
    archive, stack = Path(archive), Path(stack)
    if digest(archive) != ARCHIVE_SHA256:
        raise RuntimeError('Instructor archive hash does not match the supplied release')
    result = {}
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        if set(m.name for m in members) != set(FILE_PAIRS) or len(members)!=len(FILE_PAIRS):
            raise RuntimeError('Unexpected instructor patch entry')
        for m in members:
            if not m.isfile():
                raise RuntimeError(f'Unexpected instructor patch member {m.name}')
            expected = hashlib.sha256(tar.extractfile(m).read()).hexdigest()
            for rel in (m.name, FILE_PAIRS[m.name]):
                if digest(stack/rel) != expected:
                    raise RuntimeError(f'Instructor-supplied file differs: {rel}')
                result[rel] = expected
    return result
