"""wasm.py: compiles C++ code of the project to WebAssembly for a page of doc/ (Emscripten in ~/emsdk)."""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def compiled(source, name, others=(), generated=None, memory_mb=32):
    """`source` as one JavaScript text, the WebAssembly inside; `name()` gives a promise of the module.

    Exported: the functions of its extern "C" block. `others`: more C++ files. `generated`: texts to put in
    the include path, {file name: text}."""
    source = Path(source)
    with tempfile.TemporaryDirectory() as tmp:
        # misc.h without the network classes (Boost), which the rules do not use
        misc = (ROOT / 'misc/misc.h').read_text()
        misc = misc.replace('#include <cstdint>', '#include <cstdint>\n#include <string>\n#include <vector>', 1)
        misc = re.sub(r'^#include <boost.*\n', '', misc, flags=re.M)
        misc = re.sub(r'^namespace net = .*?(?=^template<typename T, typename U>)', '', misc, flags=re.M | re.S)
        for file, text in {'misc.h': misc, **(generated or {})}.items():
            Path(tmp, file).write_text(text)
        exported = '_' + ',_'.join(re.findall(r'^(?:void|int|const char\*) (\w+)\(', source.read_text().split('extern "C" {')[1], flags=re.M))
        command = ['em++', '-std=c++20', '-O2', '-w', f'-I{tmp}', '-Igame', '-Iplayer', '-Imisc', '-Idoc', str(source), *others,
                   'game/game.cpp', 'game/magic.cpp', 'game/zobrist.cpp', 'game/move.cpp', '-o', f'{tmp}/engine.js',
                   '-sMODULARIZE', f'-sEXPORT_NAME={name}', '-sSINGLE_FILE', '-sENVIRONMENT=web,node', '-sSTACK_SIZE=1MB',
                   f'-sINITIAL_MEMORY={memory_mb}MB', '-sALLOW_MEMORY_GROWTH', '-sEXPORTED_RUNTIME_METHODS=cwrap', f'-sEXPORTED_FUNCTIONS={exported}']
        subprocess.run(['bash', '-c', 'source ~/emsdk/emsdk_env.sh 2>/dev/null; exec "$@"', '-', *command], cwd=ROOT, check=True)
        text = Path(tmp, 'engine.js').read_text()
        assert '</script' not in text
        return text
