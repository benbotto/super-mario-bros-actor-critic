from pathlib import Path
import shutil
import subprocess
import pytest

TESTS_DIR = Path(__file__).resolve().parent
LUA_TEST_FILE = TESTS_DIR / 'scenario_test.lua'

# Adjust this path to point to your custom integration's scenario.lua
SCENARIO_LUA_FILE = (
  TESTS_DIR.parent.parent / 'custom-integrations' / 'SuperMarioBros-Nes-v0' / 'scenario.lua'
)

@pytest.mark.skipif(shutil.which('lua') is None, reason='lua interpreter not installed')
def test_scenario_lua_unit_tests() -> None:
  assert LUA_TEST_FILE.exists(), f'Missing Lua test runner: {LUA_TEST_FILE}'
  assert SCENARIO_LUA_FILE.exists(), f'Missing scenario.lua: {SCENARIO_LUA_FILE}'

  result = subprocess.run(
    ['lua', str(LUA_TEST_FILE), str(SCENARIO_LUA_FILE)],
    capture_output=True,
    text=True,
  )

  if result.returncode != 0:
    pytest.fail(
      f'Lua unit tests failed (exit code {result.returncode}):\n'
      f'{result.stdout}\n{result.stderr}'
    )
