# Public experiment keys

These are the two SynthID key configurations used for the released Qwen
WildChat corpus and detector family. They were kept private during generation
and are intentionally disclosed now so generation, g-value extraction, and
detector scoring can be reproduced exactly.

| File | Key ID | Depth | Pre-generation commitment |
|---|---|---:|---|
| `key-a.json` | `key_a` | 30 | `05d5dc446fd1e3203ce429abefd346ef12f1095223d4a4dd0bea911c95d49148` |
| `key-b.json` | `key_b` | 30 | `cd97b2f6dfc3f878103fb97738ef828b95b7e107f905e571a784598da4d7805d` |

The commitment is SHA-256 over compact, key-sorted UTF-8 JSON of the complete
`config` object. Each file retains the exact sampler configuration covered by
that commitment. These are research fixtures and must not be reused as secret
or production deployment keys.
