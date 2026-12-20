from .common import sha256
def check(path):
    if sha256(path)!='c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651':
        raise ValueError('CheMeleon integrity check failed.')
