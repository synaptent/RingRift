// Compare test identities, not line numbers. Don't load or execute test modules.
const fs = require('node:fs');
const ts = require('typescript');
const printer = ts.createPrinter({ removeComments: true });
const markers = new Set(['skip', 'todo', 'fixme', 'fail', 'failing']);

function sites(name, source) {
  const file = ts.createSourceFile(name, source, ts.ScriptTarget.Latest, true);
  if (file.parseDiagnostics.length) throw new Error(`Cannot parse test source: ${name}`);
  const found = new Map();
  const print = (node) => printer.printNode(ts.EmitHint.Unspecified, node, file);

  function visit(node, scope) {
    if (ts.isCallExpression(node)) {
      // Include the title for skip.each(...)(title, ...) and the condition for
      // Playwright's test.skip(condition, reason) inside a running test.
      let base = node.expression;
      const properties = [];
      while (ts.isPropertyAccessExpression(base) || ts.isCallExpression(base)) {
        if (ts.isPropertyAccessExpression(base)) properties.push(base.name.text);
        base = base.expression;
      }
      if (ts.isIdentifier(base) && /^x?(?:test|it|describe)$/.test(base.text)) {
        // Omit the test body, not a Playwright predicate such as
        // test.skip(({ browserName }) => browserName === 'webkit', reason).
        const args = node.arguments.filter(
          (arg, index) => index === 0 || (!ts.isFunctionExpression(arg) && !ts.isArrowFunction(arg))
        );
        const next = [...scope, [print(node.expression), ...args.map(print)]];
        if (base.text.startsWith('x') || properties.some((p) => markers.has(p))) {
          const id = JSON.stringify(next);
          found.set(id, (found.get(id) || 0) + 1);
        }
        for (const arg of node.arguments) visit(arg, next);
        return;
      }
    }
    ts.forEachChild(node, (child) => visit(child, scope));
  }
  visit(file, []);
  return found;
}

const changes = JSON.parse(fs.readFileSync(0, 'utf8'));
const errors = [];
for (const [name, [before, after]] of Object.entries(changes)) {
  const previous = sites(name, before);
  for (const [id, count] of sites(name, after)) {
    if (count > (previous.get(id) || 0)) {
      errors.push(`${name}: new or changed skip, todo or expected failure`);
    }
  }
}
process.stdout.write(JSON.stringify(errors));
