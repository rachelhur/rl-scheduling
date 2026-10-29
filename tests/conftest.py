def pytest_addoption(parser):
    parser.addoption("--record-golden", action="store_true",
                     help="Re-record the golden fixtures in tests/golden/fixtures instead of comparing against them.")
