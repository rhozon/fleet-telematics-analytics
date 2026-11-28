// node tests/js/run_core.js cases.json  ->  prints the JavaScript results of every case as JSON
const fs = require("fs");
const path = require("path");
const core = require(path.join(__dirname, "..", "..", "app", "core.js"));
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = cases.map((c) => core[c.fn].apply(null, c.args));
process.stdout.write(JSON.stringify(out));
