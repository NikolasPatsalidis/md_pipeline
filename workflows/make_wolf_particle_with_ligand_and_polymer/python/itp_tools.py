"""Small readers for GROMACS itp/gro files shared by the workflow scripts."""


def itp_sections(fname):
    """{section: [list of words per line]} with comments removed."""
    out, sec = {}, None
    for line in open(fname):
        s = line.split(';')[0].strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('['):
            sec = s.strip('[] ').lower()
            out.setdefault(sec, [])
            continue
        if sec is not None:
            out[sec].append(s.split())
    return out


def molecule_info(fname):
    """(moleculetype name, number of atoms, total mass) of an itp."""
    sec = itp_sections(fname)
    name = sec['moleculetype'][0][0]
    atoms = sec['atoms']
    return name, len(atoms), sum(float(w[7]) for w in atoms)


def molecules_from_itps(itps):
    """{moleculetype name: (natoms, mass)}."""
    info = {}
    for f in itps:
        name, n, m = molecule_info(f)
        info[name] = (n, m)
    return info


def read_gro(fname):
    """(title, atom lines, box line) of a single frame gro."""
    with open(fname) as f:
        lines = f.read().splitlines()
    n = int(lines[1])
    return lines[0], lines[2:n + 2], lines[n + 2]


def gro_molecules(atom_lines, info):
    """[(resname, count)] in gro order, molecules counted with atoms per molecule from info."""
    order, count = [], {}
    for line in atom_lines:
        name = line[5:10].strip()
        if name not in count:
            order.append(name)
            count[name] = 0
        count[name] += 1
    out = []
    for name in order:
        if name not in info:
            raise KeyError(f'residue name {name} in the gro has no itp (molecule types: {list(info)})')
        n = info[name][0]
        if count[name] % n:
            raise ValueError(f'{name}: {count[name]} atoms is not a multiple of {n} atoms per molecule')
        out.append((name, count[name]//n))
    return out
