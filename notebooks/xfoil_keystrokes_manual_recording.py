def build_keystrokes(*, geometry: str, re: float, alphas, mach=0.0, iters=200,
                     polar_file="polar.txt") -> str:
    POLAR_TEMPLATE = """\
    PLOP
    G

    {geometry}
    OPER
    VISC {re}
    MACH {mach}
    ITER {iters}
    PACC
    {polar_file}

    ASEQ {a_start} {a_end} {a_step}


    QUIT
    """
    #what blank lines do:
    #after G: exits plot submenu
    #geometry: load profile or file, if loading file use PANE to regularize number of panels
    #after {polar file}: rejects creating a dump file
    #after ASEQ: need to exit two menus until you can reach quit command