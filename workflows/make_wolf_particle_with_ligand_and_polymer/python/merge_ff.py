"""
Merge two CHARMM-GUI forcefield itps: keep the first file as is and append,
section by section, the entries of the second that the first does not have.
Entries are matched by their atom types (reversed order counts as the same).
A key present in both must have identical parameters, otherwise it stops.

Usage:
    python merge_ff.py first.itp second.itp out.itp
"""
import sys

NTYPES = {'atomtypes': 1, 'bondtypes': 2, 'pairtypes': 2, 'nonbond_params': 2,
          'angletypes': 3, 'dihedraltypes': 4}


def key_of(section, words):
    n = NTYPES[section]
    t = tuple(words[:n])
    return min(t, t[::-1])


def params_of(section, words):
    p = words[NTYPES[section]:]
    if section == 'atomtypes':
        p = p[:2] + p[3:]  # atomtype charge column is unused (the [ atoms ] charges count)
    return tuple(float(x) if x.replace('.', '', 1).replace('e-', '', 1).replace('e+', '', 1).lstrip('-').isdigit()
                 else x for x in p)


def read_sections(fname):
    """Return [(section, [lines])] in file order and {section: {key: [params]}}."""
    order, entries, section = [], {}, None
    with open(fname) as f:
        for line in f:
            s = line.split(';')[0].strip()
            if s.startswith('['):
                section = s.strip('[] ').lower()
                order.append((section, [line]))
                entries.setdefault(section, {})
                continue
            if section is None:
                order.append((None, [line]))
                continue
            order[-1][1].append(line)
            if s and section in NTYPES:
                w = s.split()
                entries[section].setdefault(key_of(section, w), []).append(params_of(section, w))
    return order, entries


first, second, out = sys.argv[1:4]
order1, ent1 = read_sections(first)
order2, ent2 = read_sections(second)

added = {}
new_lines = {}
for section, lines in order2:
    if section not in NTYPES:
        continue
    for line in lines[1:]:
        s = line.split(';')[0].strip()
        if not s:
            continue
        w = s.split()
        k = key_of(section, w)
        if k in ent1.get(section, {}):
            if ent1[section][k] != ent2[section][k]:
                raise ValueError(f'[ {section} ] {k} differs:\n  {first}: {ent1[section][k]}\n  {second}: {ent2[section][k]}')
            continue
        new_lines.setdefault(section, []).append(line if line.endswith('\n') else line + '\n')
        added[section] = added.get(section, 0) + 1

missing = [s for s in new_lines if s not in ent1]
if missing:
    raise ValueError(f'sections only in {second}: {missing}')

with open(out, 'w') as f:
    for section, lines in order1:
        body = lines
        if section in new_lines:
            # insert before the trailing blank lines of the section
            j = len(body)
            while j > 1 and not body[j - 1].strip():
                j -= 1
            body = body[:j] + [f'; --- added from {second}\n'] + new_lines[section] + body[j:]
        f.writelines(body)

print(f'written {out}')
for s in NTYPES:
    if s in ent1 or s in ent2:
        print(f'  [ {s} ]: {len(ent1.get(s, {}))} kept, {added.get(s, 0)} added')
