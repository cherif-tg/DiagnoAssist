import py_compile

try:
    py_compile.compile('data/generators/generate_patients.py', doraise=True)
    print('compiled')
except py_compile.PyCompileError as e:
    print('compile_error')
    print(e)
    raise
