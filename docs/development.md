# How sonore was developed

This page is the full account behind the README's short section
[How sonore was developed](https://github.com/choyun1/sonore#how-sonore-was-developed).

sonore began as sigtools, the code I (Adrian Cho) wrote in graduate school to
make psychoacoustic stimuli
([migrating from sigtools](https://github.com/choyun1/sonore/blob/main/docs/migrating-from-sigtools.md)).
The 0.2 redesign and everything since were developed together with Claude,
Anthropic's AI assistant, in chat sessions during 2026.

Claude wrote most of the code, tests, documentation, and gallery since 0.2,
drafted the design documents, ran the numerical checks and profiling, and
looked up and checked citations. I decided what sonore is for and what goes in
it, including its API conventions and architecture, chose the texture
recordings, and set the working rules: implement from the papers, verify
every claim numerically, document every deviation and data choice, and write a
design document before large features. I reviewed and applied each patch. The
rules are written out in
[docs/design/philosophy.md](https://github.com/choyun1/sonore/blob/main/docs/design/philosophy.md).

I have not read every line by hand. A code audit went through every module of
`src/sonore`, one sitting per module
([issue #48](https://github.com/choyun1/sonore/issues/48)). For each module,
Claude wrote a reading guide listing every claim the code makes, the test
behind it, the lines no test runs, and what happened when the code was
deliberately broken. I read the guide and parts of the code, and each sitting
fixed the bugs it found and the gaps in the tests. Beyond the audit, sonore is
checked by its test suite, by finite-difference and dense-matrix checks of the
mathematics, by cross-checks against independent implementations (listed in
[docs/references.md](https://github.com/choyun1/sonore/blob/main/docs/references.md#reference-implementations)),
and by listening to the gallery. I am responsible for sonore's correctness. If
something is wrong, please open an issue.
