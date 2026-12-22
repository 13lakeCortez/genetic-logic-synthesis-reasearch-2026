import random

go = 1
while go != 0:
    go = int(input("""
 1 - Truth Table Generator
 2 - Seed -> Table Converter
 0 - Quit program
 >> """))

    if go == 1:
        a = random.randint(3, 7)
        rows = 2 ** a
        c = random.randint(0, (2 ** rows) - 1)
        c_bin = format(c, f"0{rows}b")
        seed = [a, c]

        print(f"""
        Seed : {seed}
    """)
        print_table = True

    elif go == 2:
        a = int(input("a > "))
        if not 3 <= a <= 7:
            print("a must be 3 to 7")
            continue
        rows = 2 ** a
        c = int(input("c > "))
        if not 0 <= c <= (2 ** rows) - 1:
            print(f"c must be 0 to {(2 ** rows) - 1}")
            continue
        c_bin = format(c, f"0{rows}b")
        seed = [a, c]

        print(f"""
        Seed : {seed}
    """)
        print_table = True

    else:
        print_table = False

    if go in (1, 2) and print_table:
        names = [chr(ord("a") + i) for i in range(a)]
        print("| " + " | ".join(names) + " || O |")
        for row in range(rows):
            inputs = format(row, f"0{a}b")
            print(f"| {' | '.join(inputs)} || {c_bin[row]} |")
