exec(
    compile(
        open("/scripts/acs_install.py").read(), "acs_install", "exec", flags=0x2000
    ),
    globals(),
) if False else None
