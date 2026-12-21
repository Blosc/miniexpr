# ME_STRING / ME_BYTES: Fixed-Width Strings

This document describes miniexpr's two fixed-width string types and the
supported string operations. They differ only in code-unit width:

| dtype | code unit | NumPy | case mapping |
|---|---|---|---|
| `ME_STRING` | 4 bytes (UCS4) | `<Un` | full Unicode, truncating |
| `ME_BYTES` | 1 byte | `Sn` | ASCII-only, 1:1 |

Everything below applies to both unless it says otherwise. The two **never mix**
in one expression — NumPy raises there too, and mixing is a compile error.

## Representation

- Each element is a fixed-size array of code units (UCS4 codepoints for
  `ME_STRING`, bytes for `ME_BYTES`).
- `itemsize` is the per-element byte size; for `ME_STRING` it must be a multiple
  of 4, for `ME_BYTES` any positive size.
- The layout is NumPy's: a slot holds up to `itemsize / unit` code units and is
  NUL-padded when shorter. A value that exactly fills its slot carries **no**
  terminator, so the maximum length is `itemsize / unit`, not
  `itemsize / unit - 1`.
- Embedded NULs are not supported: the first NUL ends the value.

## Input buffers

Use `me_input_spec.itemsize` to supply the slot width in bytes. For an
array of eight-codepoint names, declare the signature and buffer as follows.

```c
uint32_t names[][8] = {
    {'a','l','p','h','a',0,0,0},
    {'b','e','t','a',0,0,0,0}
};
me_input_spec input = {"name", ME_STRING, sizeof(names[0])};
me_signature sig = ME_SIGNATURE_INITIALIZER;
sig.inputs = &input;
sig.ninputs = 1;
me_buffer buffer = {names, sizeof(names)};
```

Pass `&sig` at preparation and `&buffer` at evaluation with `block.nitems = 2`.
See [the kernel API](core-api.md) for the full lifecycle.

## Expressions

Predicates (boolean output):

- Comparisons: `==`, `!=` (string-to-string only)
- `startswith(a, b)`, `endswith(a, b)`, `contains(a, b)`

String-valued operations (string output):

| function | result |
|---|---|
| `a + b` | concatenation; either side may be a literal |
| `lower(s)`, `upper(s)` | full Unicode case mapping, as NumPy does |
| `strip(s)`, `lstrip(s)`, `rstrip(s)` | whitespace trimming |
| `removeprefix(s, p)`, `removesuffix(s, p)` | drop `p` when present |
| `replace(s, old, new)` | replace every occurrence |
| `substr(s, start, len)` | slice; negative `start` counts from the end |
| `split_part(s, sep, k)` | `k == 0` is the head, `k == 1` the remainder |

`split_part` stands in for Python's `s.split(sep, 1)` plus tuple unpacking.
With the separator absent it yields the whole string for `k == 0` and the empty
string for `k > 0`, where Python's unpack would raise. Guard with `contains()`
first if you need Python's behaviour.

`upper`/`lower` are **width-preserving**, as NumPy is. They apply Python's
full case mapping, which can expand (`ß` -> `SS`, `İ` -> two codepoints), and a
value whose mapping does not fit its slot is **truncated** — exactly what
`np.strings.upper` does, e.g. `"straße"` in `<U6` gives `"STRASS"`. Widen the
operand if you need the expansion to survive.

For `ME_BYTES` the mapping is ASCII-only, again as NumPy does for `S`, so it is
1:1 and bytes >= 0x80 are left alone.

`strip`/`lstrip`/`rstrip` trim Unicode whitespace for `ME_STRING` and
`bytes.strip()`'s ASCII set for `ME_BYTES`, again matching NumPy.

## Output width inference

Call `me_describe` on the prepared kernel and read
`me_kernel_info.output_itemsize`. This is the fixed byte width of each
output slot. An operation such as `replace` may need a conservative bound.
Preparation rejects expressions whose width cannot be bounded statically.

The host can pack fixed-width output into a variable-length representation
after evaluation. The classic Arrow output helpers have been removed.

## String Literals

Literals are UTF-8 and can be written with double or single quotes, optionally
with a `b` prefix (`b'x'`), which is accepted so that Python's `repr()` of a
bytes scalar round-trips. The prefix does not change how the literal is stored:
literals are always UCS4 and are read code-unit-wise against the operand. A
literal with a **non-ASCII** codepoint against an `ME_BYTES` operand is a compile
error, since a codepoint and a byte only agree below 0x80.

Supported escapes:

- `\\`, `\"`, `\'`, `\n`, `\t`
- Unicode escapes: `\uXXXX`, `\UXXXXXXXX`

Example: `"α"` matches U+03B1 (Greek alpha).

## Menudet

String kernels run in the interpreter. See [string locals and return
values](menudet-syntax.md#strings-in-dsl-kernels) for width constraints.
