# Design constraints for the review panel

These rules define how the review panel looks and behaves. Each one names the
problem it prevents and where it is enforced. The panel is implemented in
[`panelHtml.ts`](../vscode-extension/src/panelHtml.ts).

## 1. Every outcome has its own state

The panel renders four states from one module and one stylesheet.

| State | Function | What it must answer |
|---|---|---|
| Result | `renderPanelHtml` | What is the verdict, and how confident is each comment's location? |
| Loading | `renderLoadingHtml` | What was sent, where, and what happens next? |
| Empty | `renderEmptyHtml` | Why was nothing found, and what would change that? |
| Error | `renderErrorHtml` | What failed, and what is the specific fix? |

*Prevents:* a review that ends without a visible explanation. The two most
likely first runs are a clean tree and a backend that is not running. The empty
state explains that `git.ts` runs plain `git diff`, which excludes staged work.

*Enforced by:* the state tests in `src/test/panelHtml.test.ts`. One of them
checks that all four states use the same CSP and design tokens.

## 2. Type is a five-step scale at two weights

`--t-display` / `--t-lead` / `--t-body` / `--t-small` / `--t-micro`, at 400
and 600 only. Every size outside the gauge graphic comes from the scale.

*Prevents:* a flat hierarchy, where headings, captions and table cells are
nearly the same size.

## 3. Space follows a 4px rhythm

`--s-1` … `--s-7`. Spacing uses these tokens instead of individual `em` values.

*Prevents:* inconsistent spacing that hides which elements belong together.

## 4. One dominant element per state

In the result state, this is the gauge and the verdict sentence. Model name,
mode and file count use `--t-micro` in the quiet colour. The 28-feature table
sits inside a `<details>` element.

*Prevents:* several elements competing for attention equally.

## 5. Colour has a meaning, and there is one accent

* Green and red mean MERGE and CLOSE. Nothing else uses them.
* `--accent` marks elements that are clickable or anchored. Nothing else uses it.
* Every value resolves through a `--vscode-*` token, so the panel follows the
  user's theme.

*Prevents:* decorative colour that readers could mistake for information.

## 6. A coloured left border shows anchor confidence

`data-precision="line"` gets a solid accent bar, `"file"` a hairline and
`"inferred-file"` a dashed hairline. An unanchored comment gets no bar.

The bar shows how firmly the heuristic in `anchoring.ts` matched a comment to a
location. The bar, the chip colour and the tooltip carry the same information.

*Prevents:* an estimated location that looks as certain as an exact match.

## 7. Icons are one family

Three inline SVGs at 16×16, 1.5 stroke, round caps, `currentColor` and no fill,
plus the matching gutter asset in `media/`. The panel uses no emoji.

*Prevents:* icons that ignore the user's theme. The platform font sets the
colour and size of an emoji, while `currentColor` follows the theme.

*Enforced by:* the emoji test in `src/test/panelHtml.test.ts`.

## 8. Motion reports state

The panel has one animation, the indeterminate bar in the loading state. It runs
only while a request is in flight and is disabled under
`prefers-reduced-motion`.

*Prevents:* movement that suggests activity or progress the backend has not
reported. The backend reports no per-step progress, so the loading state names
the steps and shows an indeterminate bar.

## 9. Interpreting the score

A verdict identifies the model prediction. The number is an uncalibrated
score. A 50% threshold determines the MERGE or CLOSE label, and a separate
tick shows the observed training merge rate of 643/890 (72% rounded).
The text names both and treats scores within two percentage points of the
training rate as approximately level. The [evaluation](evaluation.md)
explains why this is only a reference for an unstaged diff.

## 10. Checking the rendered panel

The renderer in [panelHtml.ts](../vscode-extension/src/panelHtml.ts) can
run without the editor. Render all four states at narrow and wide widths,
provide theme tokens and stub `acquireVsCodeApi` for browser previews.
Check the gauge labels, wrapping, contrast, comment locations and warnings.
Exercise command activation and navigation in a VS Code host.
