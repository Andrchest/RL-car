# Historical demo recordings

The pre-physics-fix action recordings are retained in Git at commit
`de3b59d3af3086b71d57b1dd12aebdcde3549415`, outside this directory's active
recording set. Their immutable Git blob IDs are:

- Level 1, seed 0: `086d2a211ecefd59d4d7615bb69bee252988e695`
- Level 3, seed 7: `c120ba701bfe78db49b4610d922feda3a58eed2b`

To inspect them without changing the working tree:

```bash
git show de3b59d:demos/level1-seed0-path.json
git show de3b59d:demos/level3-seed7-path.json
```

These references require the repository's Git history; they are not standalone
copies in a source archive without `.git`.
