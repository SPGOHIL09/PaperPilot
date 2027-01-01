/* LaTeX in answers and passages, rendered as native MathML (no library, no requests).
   split(text) cuts text into parts: {text} (show as is), {text, literal: true} (formula we cannot
   render: show as is, never look for citations in it) or {text, tree, display, delimited} (formula).
   The `text` fields always join back to the input, so nothing is lost when a formula is not understood.
   split() and parse() are pure; only render() touches the DOM, and it sets text with textContent only. */
"use strict";

const PaperMath = (function () {
  const MATHML = "http://www.w3.org/1998/Math/MathML"; // a namespace name: never fetched
  const MAX_LENGTH = 2000;
  const MAX_DEPTH = 40;

  function table(source) {
    const out = new Map();
    for (const pair of source.trim().split(/\s+/)) {
      const at = pair.indexOf(":", 1); // from 1: the name itself can be ":"
      out.set(pair.slice(0, at), pair.slice(at + 1));
    }
    return out;
  }
  const names = (source) => new Set(source.trim().split(/\s+/));

  const LETTERS = table(`
    alpha:α beta:β gamma:γ delta:δ epsilon:ϵ varepsilon:ε zeta:ζ eta:η theta:θ vartheta:ϑ iota:ι
    kappa:κ lambda:λ mu:μ nu:ν xi:ξ pi:π varpi:ϖ rho:ρ varrho:ϱ sigma:σ varsigma:ς tau:τ upsilon:υ
    phi:ϕ varphi:φ chi:χ psi:ψ omega:ω ell:ℓ hbar:ℏ imath:ı jmath:ȷ
    Gamma:Γ Delta:Δ Theta:Θ Lambda:Λ Xi:Ξ Pi:Π Sigma:Σ Upsilon:Υ Phi:Φ Psi:Ψ Omega:Ω
    infty:∞ partial:∂ nabla:∇ emptyset:∅ varnothing:∅ top:⊤ bot:⊥ Re:ℜ Im:ℑ aleph:ℵ
    prime:′ dagger:† ddagger:‡ checkmark:✓ sharp:♯ varkappa:ϰ square:□ Box:□ triangle:△ ldots:… dots:… dotsc:… dotsb:⋯
    cdots:⋯ vdots:⋮ ddots:⋱ angle:∠ degree:°`);
  const OPERATORS = table(`
    times:× cdot:⋅ div:÷ pm:± mp:∓ ast:∗ star:⋆ circ:∘ bullet:∙ oplus:⊕ ominus:⊖ otimes:⊗ odot:⊙
    leq:≤ le:≤ geq:≥ ge:≥ leqslant:⩽ geqslant:⩾ lesssim:≲ gtrsim:≳ ll:≪ gg:≫ neq:≠ ne:≠ equiv:≡
    approx:≈ sim:∼ simeq:≃ cong:≅ propto:∝ asymp:≍ coloneqq:≔ coloneq:≔ triangleq:≜ doteq:≐ prec:≺ succ:≻
    preceq:⪯ succeq:⪰ lt:< gt:>
    in:∈ notin:∉ ni:∋ subset:⊂ subseteq:⊆ supset:⊃ supseteq:⊇ cup:∪ cap:∩ setminus:∖ backslash:\\
    to:→ rightarrow:→ leftarrow:← gets:← leftrightarrow:↔ uparrow:↑ downarrow:↓ updownarrow:↕
    longrightarrow:⟶ longleftarrow:⟵ mapsto:↦ Rightarrow:⇒ Leftarrow:⇐ Leftrightarrow:⇔ implies:⟹ Longrightarrow:⟹
    iff:⟺ Longleftrightarrow:⟺ subsetneq:⊊ nearrow:↗ searrow:↘ hookrightarrow:↪ rightsquigarrow:⇝
    land:∧ wedge:∧ lor:∨ vee:∨ neg:¬ lnot:¬ forall:∀ exists:∃ perp:⊥ parallel:∥ mid:∣ models:⊨
    vdash:⊢ triangleright:▷ triangleleft:◁ colon::
    sum:∑ prod:∏ int:∫ oint:∮ bigcup:⋃ bigcap:⋂ bigoplus:⨁ bigotimes:⨂ bigvee:⋁ bigwedge:⋀`);
  const FENCES = table(`
    langle:⟨ rangle:⟩ lvert:| rvert:| vert:| lVert:‖ rVert:‖ Vert:‖ lfloor:⌊ rfloor:⌋ lceil:⌈
    rceil:⌉ lbrace:{ rbrace:} lbrack:[ rbrack:] {:{ }:} |:‖`);
  const LIMITS = names("sum prod bigcup bigcap bigoplus bigotimes bigvee bigwedge");
  const LIMIT_FUNCTIONS = names("max min sup inf lim limsup liminf argmax argmin Pr");
  const FUNCTIONS = names(`log ln lg exp sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan
    arg det dim ker deg gcd hom max min sup inf lim limsup liminf argmax argmin Pr`);
  const ACCENTS = table(`
    hat:^ widehat:^ tilde:~ widetilde:~ bar:‾ overline:‾ vec:→ overrightarrow:→ dot:˙ ddot:¨
    check:ˇ breve:˘ overbrace:⏞`);
  const UNDER = table("underline:_ underbrace:⏟");
  const FONTS = table(`
    mathbf:bold bm:bold boldsymbol:bold mathbfit:bold mathbb:double mathbbm:double mathds:double
    mathcal:script mathscr:script euscr:script mathfrak:fraktur mathsf:sans mathtt:mono
    mathrm:roman mathnormal:italic mathit:roman`);
  const FONT_SWITCHES = table("rm:roman bf:bold cal:script sf:sans tt:mono it:roman");
  const TEXT = names("text textrm textbf textit texttt textsc textsf textnormal textup mbox emph");
  const SPACES = table(`
    ,:0.167em thinspace:0.167em ::0.222em >:0.222em ;:0.278em !:0em quad:1em qquad:2em enspace:0.5em`);
  SPACES.set(" ", "0.25em");
  // layout hints with no characters of their own
  const IGNORED = names(`displaystyle textstyle scriptstyle scriptscriptstyle limits nolimits
    allowbreak nobreak mathopen mathclose mathrel mathbin mathord mathpunct`);
  const SIZED = /^(?:left|right|middle|[bB]igg?[lrm]?)$/;
  const ESCAPED = "%_&$#";
  const FRACTIONS = names("frac tfrac dfrac cfrac binom tbinom dbinom");
  const STACKS = names("underset overset stackrel");

  const takesArgument = (name) =>
    ACCENTS.has(name) || UNDER.has(name) || FONTS.has(name) || TEXT.has(name) || SIZED.test(name) ||
    FRACTIONS.has(name) || STACKS.has(name) || name === "sqrt" || name === "operatorname";

  // first code points of the Unicode math alphabets (capitals, small letters, digits)
  const ALPHABETS = {
    bold: [0x1d400, 0x1d41a, 0x1d7ce],
    double: [0x1d538, 0x1d552, 0x1d7d8],
    script: [0x1d49c, 0x1d4b6, null],
    fraktur: [0x1d504, 0x1d51e, null],
    sans: [0x1d5a0, 0x1d5ba, 0x1d7e2],
    mono: [0x1d670, 0x1d68a, 0x1d7f6],
  };
  const IRREGULAR = {
    double: table("C:ℂ H:ℍ N:ℕ P:ℙ Q:ℚ R:ℝ Z:ℤ"),
    script: table("B:ℬ E:ℰ F:ℱ H:ℋ I:ℐ L:ℒ M:ℳ R:ℛ e:ℯ g:ℊ o:ℴ"),
    fraktur: table("C:ℭ H:ℌ I:ℑ R:ℜ Z:ℨ"),
  };

  function styled(char, font) {
    const starts = ALPHABETS[font];
    if (!starts) return char;
    if (IRREGULAR[font] && IRREGULAR[font].has(char)) return IRREGULAR[font].get(char);
    const code = char.codePointAt(0);
    const from = (start, first) => (start === null ? char : String.fromCodePoint(start + code - first));
    if (/^[A-Z]$/.test(char)) return from(starts[0], 65);
    if (/^[a-z]$/.test(char)) return from(starts[1], 97);
    if (/^[0-9]$/.test(char)) return from(starts[2], 48);
    if (font === "bold" && /^[Α-Ω]$/.test(char)) return from(0x1d6a8, 0x391);
    if (font === "bold" && /^[α-ω]$/.test(char)) return from(0x1d6c2, 0x3b1);
    return char;
  }

  // ---------- parser: LaTeX source -> [{tag, text | children, attrs}] ----------

  class Unsupported extends Error {}

  const node = (tag, content, attrs) =>
    typeof content === "string" ? { tag, text: content, attrs } : { tag, children: content, attrs };
  const row = (children) => (children.length === 1 ? children[0] : node("mrow", children));
  const space = (width) => node("mspace", [], { width });
  const fence = (char, stretchy) =>
    node("mo", char, { stretchy: String(stretchy), ...(/[|‖]/.test(char) ? { lspace: "0", rspace: "0" } : {}) });

  function letter(char, font) {
    const upright = font === "roman" || /^[Α-Ω∞′†‡✓…⋯⋮⋱°⊤⊥∅∇]$/.test(char);
    return node("mi", styled(char, font), upright ? { mathvariant: "normal" } : undefined);
  }

  /* strict: the source had no delimiters, so anything that looks like code is refused */
  function parse(source, strict) {
    let at = 0;
    let depth = 0;

    const fail = (why) => {
      throw new Unsupported(why);
    };
    const skipSpace = () => {
      while (/\s/.test(source[at] || "")) at += 1;
    };
    const command = () => {
      const m = /^\\([A-Za-z]+|[\s\S])/.exec(source.slice(at));
      if (!m) fail("lone backslash");
      at += m[0].length;
      return /\s/.test(m[1]) ? " " : m[1];
    };

    // the characters of {...}, for \text and \operatorname
    function verbatim() {
      skipSpace();
      const m = /^\{((?:[^{}\\$]|\\[%_&$# ,-])*)\}/.exec(source.slice(at));
      if (!m) fail("text argument");
      at += m[0].length;
      const text = m[1].replace(/\\([%_&$# -])/g, "$1").replace(/\\,/g, " ");
      return text.replace(/^\s+|\s+$/g, "\u00a0"); // MathML trims plain spaces: "x \text{ if } y"
    }

    function group(font) {
      at += 1; // {
      const children = parseRow(font, "}");
      if (source[at] !== "}") fail("unclosed group");
      at += 1;
      return row(children);
    }

    function argument(font) {
      skipSpace();
      if (at >= source.length || source[at] === "}") fail("missing argument");
      return source[at] === "{" ? group(font) : atom(font, true);
    }

    function script(font) {
      at += 1; // _ or ^
      skipSpace();
      const word = /^[A-Za-z]{2,}/.exec(source.slice(at));
      if (word && strict) fail("looks like an identifier");
      if (word && word[0].length > 2) {
        at += word[0].length; // N_params: clearly meant as one subscript
        return node("mi", word[0]);
      }
      return argument(font);
    }

    function delimiter() {
      skipSpace();
      let char = source[at];
      if (char === "\\") {
        const name = command();
        char = FENCES.get(name) || (/arrow$/.test(name) && OPERATORS.get(name)) || fail("delimiter");
      } else {
        if (!char || !"()[]|/.<>".includes(char)) fail("delimiter");
        at += 1;
        char = { "<": "⟨", ">": "⟩" }[char] || char;
      }
      return char;
    }

    function commandAtom(font) {
      const name = command();
      if (LETTERS.has(name)) return letter(LETTERS.get(name), font);
      if (OPERATORS.has(name)) {
        return { ...node("mo", OPERATORS.get(name)), limits: LIMITS.has(name) };
      }
      if (FENCES.has(name)) return fence(FENCES.get(name), false);
      if (FUNCTIONS.has(name)) return { ...node("mi", name, { mathvariant: "normal" }), fn: true, limits: LIMIT_FUNCTIONS.has(name) };
      if (SPACES.has(name)) return space(SPACES.get(name));
      if (IGNORED.has(name)) return null;
      if (ESCAPED.includes(name)) return node("mtext", name);
      if (SIZED.test(name)) {
        const char = delimiter();
        return char === "." ? null : fence(char, true);
      }
      if (FONTS.has(name)) return argument(FONTS.get(name));
      if (TEXT.has(name)) return node("mtext", verbatim(), name === "textbf" ? { class: "math-bold" } : undefined);
      if (ACCENTS.has(name)) {
        return { ...node("mover", [argument(font), node("mo", ACCENTS.get(name))], { accent: "true" }), over: name === "overbrace" };
      }
      if (UNDER.has(name)) {
        return { ...node("munder", [argument(font), node("mo", UNDER.get(name))]), under: name === "underbrace" };
      }
      if (name === "operatorname") {
        const limits = source[at] === "*";
        if (limits) at += 1;
        // papers often wrap the name in one font command: \operatorname{\mathsf{Att}}
        const styled = /^\{\\math(?:sf|rm|bf|it|tt)\{([A-Za-z -]+)\}\}/.exec(source.slice(at));
        if (styled) at += styled[0].length;
        return { ...node("mi", styled ? styled[1] : verbatim(), { mathvariant: "normal" }), fn: true, limits };
      }
      if (FRACTIONS.has(name)) {
        const parts = [argument(font), argument(font)];
        if (!name.endsWith("binom")) return node("mfrac", parts);
        return node("mrow", [fence("(", true), node("mfrac", parts, { linethickness: "0" }), fence(")", true)]);
      }
      if (name === "sqrt") {
        skipSpace();
        if (source[at] !== "[") return node("msqrt", [argument(font)]);
        at += 1;
        const index = row(parseRow(font, "]"));
        if (source[at] !== "]") fail("unclosed root index");
        at += 1;
        return node("mroot", [argument(font), index]);
      }
      if (STACKS.has(name)) {
        const extra = argument(font);
        return node(name === "underset" ? "munder" : "mover", [argument(font), extra]);
      }
      return fail(`\\${name}`);
    }

    // one unit without its scripts; `single` takes one letter or digit, as an unbraced argument does
    function atom(font, single) {
      const char = String.fromCodePoint(source.codePointAt(at));
      if (char === "\\") return commandAtom(font);
      if (char === "{") return group(font);
      const rest = source.slice(at);
      const number = (single ? /^\d/ : /^(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?/).exec(rest);
      if (number) {
        at += number[0].length;
        return node("mn", Array.from(number[0], (c) => styled(c, font)).join(""));
      }
      // whole words ("model", "LoRA") stay upright and together; short runs are separate variables
      const word = single ? null : (font === "roman" ? /^[A-Za-z]{2,}/ : /^[A-Za-z]{4,}/).exec(rest);
      if (word) {
        at += word[0].length;
        return node("mi", Array.from(word[0], (c) => styled(c, font)).join(""));
      }
      if ("&$}".includes(char) || (strict && "\"`".includes(char))) fail(char);
      at += char.length;
      if (/\p{L}/u.test(char)) return letter(char, font);
      if (char === "~") return space("0.25em");
      if ("()[]|".includes(char)) return fence(char, false);
      if (char === "-") return node("mo", "−");
      if ("+=<>*/,;:!".includes(char) || /[\u2190-\u22ff\u2a00-\u2aff±×÷]/.test(char)) return node("mo", char);
      return node("mtext", char);
    }

    function withScripts(base, font) {
      let sub = null;
      let sup = null;
      let primes = "";
      for (;;) {
        skipSpace();
        if (source[at] === "'") {
          if (sup) fail("prime after superscript");
          primes += "′";
          at += 1;
        } else if (source[at] === "_") {
          if (sub) fail("double subscript");
          sub = script(font) || fail("empty script");
        } else if (source[at] === "^") {
          if (sup) fail("double superscript");
          sup = script(font) || fail("empty script");
        } else {
          break;
        }
      }
      if (primes) {
        const mark = node("mo", primes);
        sup = sup ? node("mrow", [mark, sup]) : mark;
      }
      if (!sub && !sup) return base;
      const core = base || node("mrow", []);
      const limits = core.limits || (core.under && !sup) || (core.over && !sub);
      const tags = limits ? ["munder", "mover", "munderover"] : ["msub", "msup", "msubsup"];
      const made = sub && sup ? node(tags[2], [core, sub, sup]) : sub ? node(tags[0], [core, sub]) : node(tags[1], [core, sup]);
      if (core.limits) made.movable = true;
      if (core.fn) made.fn = true;
      return made;
    }

    function parseRow(font, close) {
      depth += 1;
      if (depth > MAX_DEPTH) fail("nested too deeply");
      const out = [];
      let current = font;
      for (;;) {
        skipSpace();
        if (at >= source.length || source[at] === close) break;
        const change = /^\\(rm|bf|cal|sf|tt|it)(?![A-Za-z])/.exec(source.slice(at));
        if (change) {
          at += change[0].length;
          current = FONT_SWITCHES.get(change[1]);
          continue;
        }
        const bare = "_^'".includes(source[at]);
        const base = bare ? null : atom(current, false);
        if (!bare && !base) continue;
        const made = withScripts(base, current);
        const before = out[out.length - 1];
        // a sign, not a subtraction: no space around it
        if (made.tag === "mo" && "+−±∓".includes(made.text) && (!before || (before.tag === "mo" && !/[)\]}|‖⟩]/.test(before.text)))) {
          made.attrs = { ...made.attrs, form: "prefix" };
        }
        out.push(made);
        skipSpace();
        if (made.fn && /^(?:[A-Za-z0-9|]|\\(?!left|big|Big|[,;:! ]))/.test(source.slice(at))) out.push(space("0.167em"));
      }
      depth -= 1;
      return out;
    }

    if (source.length > MAX_LENGTH) return null;
    try {
      const children = parseRow(null, null);
      return children.some((child) => child.tag !== "mspace") ? children : null;
    } catch (err) {
      if (err instanceof Unsupported) return null;
      throw err;
    }
  }

  // ---------- splitting text into prose and formulas ----------

  const CITATION = /^\[\d+\]/;

  // without commands, their argument and braced scripts
  const outsideGroups = (body) =>
    body.replace(/\\[A-Za-z]+(?:\{[^{}]*\})?/g, " ").replace(/[_^]\{[^{}]*\}/g, " ");
  const hasWords = (body) => /[A-Za-z]{2,}[,.]?\s+[A-Za-z]{2,}/.test(outsideGroups(body));

  function dollarsAreMath(body, next) {
    if (/^\s|\s$|\n/.test(body) || /[A-Za-z0-9]/.test(next)) return false; // "$5 and $10"
    if (/(?:^|\s)[A-Za-z]{2,}(?=\s|$)/.test(outsideGroups(body))) return false; // prose between two prices
    if (/^[\d.,]+(?![\d.,])/.test(body)) return /[\\^_]/.test(body);
    return /^[A-Za-z]$|[\\^_=<>+]|^[A-Za-z]\(.*\)$/.test(body);
  }

  // a delimited formula starting at `at`: {body, end, display}, or null
  function delimited(text, at) {
    const two = text.slice(at, at + 2);
    const close = { "\\(": "\\)", "\\[": "\\]", "$$": "$$" }[two];
    if (close) {
      const end = text.indexOf(close, at + 2);
      if (end === -1 || end - at > MAX_LENGTH) return null;
      const body = text.slice(at + 2, end);
      if (!body.trim() || /\n\s*\n/.test(body) || body.includes(two)) return null;
      // escaped brackets around prose or plain numbers: \[Smith et al., 2024\], \[0.1, 0.2\]
      if (hasWords(body) || (two === "\\[" && !/[\\^_=<>+]/.test(body))) return null;
      if (/^(?:\\[dwsDWSb.]|[.*+?()|[\]\\])+$/.test(body.trim())) return null; // an escaped regex: \[.*?\]
      return { body, end: end + 2, display: two !== "\\(" };
    }
    if (text[at] !== "$" || /[A-Za-z0-9\\$]/.test(text[at - 1] || "")) return null;
    const end = text.indexOf("$", at + 1);
    if (end === -1 || end - at > MAX_LENGTH || text[end - 1] === "\\" || text[end + 1] === "$") return null;
    const body = text.slice(at + 1, end);
    return dollarsAreMath(body, text[end + 1] || "") ? { body, end: end + 1, display: false } : null;
  }

  // the end of the piece starting at `from`: the next space outside braces, a few LaTeX spaces excepted
  function pieceEnd(text, from) {
    let depth = 0;
    let firstSpace = -1;
    const limit = Math.min(text.length, from + MAX_LENGTH);
    for (let i = from; i < limit; i += 1) {
      const char = text[i];
      if (char === "\\") {
        i += 1;
      } else if (char === "{") {
        depth += 1;
      } else if (char === "}") {
        depth -= 1;
      } else if (/\s/.test(char)) {
        if (firstSpace === -1) firstSpace = i;
        if (depth <= 0 && !continues(text.slice(from, i), text.slice(i, i + 3))) return i;
      } else if (depth <= 0 && i > from) {
        const rest = text.slice(i, i + 12);
        // a citation ends the formula, but \sqrt[3]{x} is not a citation
        if (CITATION.test(rest) && !/\\(?:sqrt|left|right|[bB]igg?[lrm]?)$/.test(text.slice(from, i))) return i;
        if (/^-[A-Za-z]{3}/.test(rest)) return i; // \ell_{2}-norm
      }
    }
    return depth <= 0 || firstSpace === -1 ? limit : firstSpace;
  }

  // LaTeX puts a space after a command that is followed by a letter: "r\ll d_{model}", "2\times r"
  function continues(before, after) {
    const m = /\\([A-Za-z]+)$/.exec(before);
    if (!m || !/^ \S/.test(after)) return false;
    if (takesArgument(m[1])) return true;
    if (/^ [A-Za-z][_^\\(=]/.test(after)) return true;
    return OPERATORS.has(m[1]) && m[0].length < before.length && /^ [A-Za-z](?![A-Za-z'’-])/.test(after);
  }

  // words between spaces are prose in braces, e.g. "{first use of \tau : none}"; {\rm two words} is not
  function hasProse(piece) {
    if (!/\s/.test(piece) || /^\{\\(?:rm|bf|cal|sf|tt|it)(?![A-Za-z])/.test(piece)) return false;
    const bare = piece
      .replace(/\\(?:rm|bf|cal|sf|tt|it)\s+[A-Za-z]+/g, "\\") // {\rm model}
      .replace(/\\\s/g, "\\") // control space: FNR,\ \ FPR
      .replace(/\\[A-Za-z]+\*?(?:\{[^{}]*\})?/g, "\\")
      .replace(/[_^]\{[^{}]*\}/g, "\\");
    // a space after a command only ends its name: \partial Loss
    return /[A-Za-z]{2,}[,.:;]?\s|[^\\\s]\s+[A-Za-z]{3,}/.test(bare);
  }

  function looksLikeMath(piece) {
    if (hasProse(piece)) return false;
    if (/\/\/|^[~.]?\.?\/|["`]/.test(piece)) return false; // URLs, paths, code
    const noGroups = piece.replace(/\\[A-Za-z]+/g, "\\").replace(/\{[^{}]*\}/g, "");
    if (/\\[A-Za-z]/.test(piece)) return !/[A-Za-z]{4,}\\/.test(noGroups); // not path\to
    if (/^[\d.,\\\s]*\d\\%$/.test(piece)) return true; // 24.5\%
    // no command: only single letters with braced scripts, e.g. W=W_{0}+BA, 10^{-4}
    if (!/[A-Za-z0-9)\]|][_^]\{/.test(piece)) return false;
    if (!/^[A-Za-z0-9_^{}()[\]|=+\-*/<>,.:;'!−×≤≥∈→]+$/.test(piece)) return false;
    if (/[_^](?!\{)|[^_^]\{|^\{|\{\}|\/.*\/|\.[A-Za-z]/.test(piece)) return false;
    if (/[A-Za-z]{4,}/.test(noGroups)) return false;
    for (const m of piece.matchAll(/([A-Za-z0-9]+)_\{/g)) if (!/^\d*[A-Za-z]$/.test(m[1])) return false;
    return true;
  }

  const count = (text, char) => text.split(char).length - 1;

  // prose punctuation around a piece is not part of the formula: "(\alpha," -> "(", "\alpha", ","
  function trimPiece(piece) {
    let from = 0;
    let to = piece.length;
    for (;;) {
      const body = piece.slice(from, to);
      if (/^["“‘']/.test(body) || (body[0] === "(" && count(body, "(") > count(body, ")"))) from += 1;
      else if (body.length > 1 && body[body.length - 2] !== "\\" && (/[.,;:!?"”’]$/.test(body) || (body.endsWith(")") && count(body, ")") > count(body, "(")))) to -= 1;
      else return [piece.slice(0, from), body, piece.slice(to)];
    }
  }

  function split(text) {
    const parts = [];
    const add = (chunk) => {
      const last = parts[parts.length - 1];
      if (!chunk) return;
      if (last && !last.tree && !last.literal) last.text += chunk;
      else parts.push({ text: chunk });
    };
    const addPiece = (piece) => {
      const [before, body, after] = trimPiece(piece);
      const tree = looksLikeMath(body) ? parse(body, true) : null;
      if (!tree) return false;
      add(before);
      parts.push({ text: body, tree, display: false, delimited: false });
      add(after);
      return true;
    };
    // prose without delimited formulas: look at it piece by piece
    const addProse = (prose) => {
      if (!/[\\^_]/.test(prose)) return add(prose);
      let at = 0;
      while (at < prose.length) {
        const skipped = /^(?:\s+|\[\d+\])/.exec(prose.slice(at, at + 40));
        if (skipped) {
          add(skipped[0]);
          at += skipped[0].length;
          continue;
        }
        const block = /^\\begin\{([A-Za-z]+\*?)\}/.exec(prose.slice(at, at + 40));
        const stop = block ? prose.indexOf(`\\end{${block[1]}}`, at) : -1;
        if (stop !== -1) {
          const end = stop + block[1].length + 6;
          parts.push({ text: prose.slice(at, end), literal: true });
          at = end;
          continue;
        }
        let end = pieceEnd(prose, at);
        const piece = prose.slice(at, end);
        if (!addPiece(piece)) {
          // a formula we cannot render stays whole; braces in prose or JSON may still hold one
          const word = /^\S+/.exec(piece)[0];
          if (!word.includes("\\")) end = at + word.length;
          add(prose.slice(at, end));
        }
        at = end;
      }
    };

    let from = 0;
    let at = 0;
    const openers = /[\\$`]/g;
    for (;;) {
      openers.lastIndex = at;
      const m = openers.exec(text);
      if (!m) break;
      at = m.index;
      if (m[0] === "`") {
        const code = /^(?:```[\s\S]*?```|`[^`\n]+`(?!`))/.exec(text.slice(at));
        if (code) {
          addProse(text.slice(from, at));
          add(code[0]);
          from = at + code[0].length;
        }
        at += code ? code[0].length : /^`+/.exec(text.slice(at))[0].length;
        continue;
      }
      const found = delimited(text, at);
      if (!found) {
        at += text[at] === "\\" || text.startsWith("$$", at) ? 2 : 1;
        continue;
      }
      addProse(text.slice(from, at));
      const source = text.slice(at, found.end);
      const tree = parse(found.body, false);
      parts.push(tree ? { text: source, tree, display: found.display, delimited: true } : { text: source, literal: true });
      at = found.end;
      from = at;
    }
    addProse(text.slice(from));
    return parts;
  }

  /* While streaming: how much of `text` ends with a complete delimited formula and can be rendered.
     A formula at the very end waits: the next token can still change it ("$5=$" + "10"). */
  function settled(text) {
    let end = 0;
    let at = 0;
    for (const part of split(text)) {
      at += part.text.length;
      if (part.delimited && at < text.length) end = at;
    }
    return end;
  }

  // the [n] in a formula's source, without optional arguments (\sqrt[3]{x}, \\[2]) and sized brackets
  function citationsIn(source) {
    const found = new Set();
    for (const m of source.matchAll(/(\\(?:sqrt|left|right|middle|[bB]igg?[lrm]?|\\)\s*)?\[(\d+)\](?!\s*\{)/g)) {
      if (!m[1]) found.add(Number(m[2]));
    }
    return [...found];
  }

  // a block formula already breaks the line; pre-wrap would show the newlines around it as a gap
  function trimAfterBlock(text) {
    const rest = text.trimStart();
    return !rest || text.slice(0, text.length - rest.length).includes("\n") ? rest : text;
  }
  function trimBeforeBlock(text) {
    const rest = text.trimEnd();
    return text.slice(rest.length).includes("\n") ? rest : text;
  }

  /* split(), ready to show: prose and literal parts get `shown` (text without the newlines around block
     formulas); formula and literal parts get `cites`, the `valid` citation numbers inside them, to be
     shown after the part. `afterBlock`: the text continues right after a block formula. */
  function layout(text, valid, afterBlock) {
    const parts = split(text);
    const isBlock = (part) => Boolean(part && part.tree && part.display);
    let after = Boolean(afterBlock);
    parts.forEach((part, i) => {
      part.cites = valid && (part.tree || part.literal) ? citationsIn(part.text).filter((n) => valid.has(n)) : [];
      if (!part.tree) {
        part.shown = after ? trimAfterBlock(part.text) : part.text;
        if (isBlock(parts[i + 1])) part.shown = trimBeforeBlock(part.shown);
      }
      // citations after a block are on a line of their own: keep the newlines that end it
      after = isBlock(part) && part.cites.length === 0;
    });
    return parts;
  }

  /* Streaming: push(text) returns {parts, tail}: the parts that are now complete (add them before the
     tail) and the raw text still waiting (replaces the previous tail). */
  function createStream() {
    let pending = "";
    let afterBlock = false;
    return {
      push(text) {
        pending += text;
        const end = settled(pending);
        const parts = end ? layout(pending.slice(0, end), null, afterBlock) : [];
        if (end) {
          afterBlock = parts[parts.length - 1].display;
          pending = pending.slice(end);
        }
        return { parts, tail: afterBlock ? trimAfterBlock(pending) : pending };
      },
    };
  }

  // ---------- DOM ----------

  function build(item, display) {
    // limits go above and below only in display formulas
    const inline = { munder: "msub", mover: "msup", munderover: "msubsup" };
    const made = document.createElementNS(MATHML, item.movable && !display ? inline[item.tag] : item.tag);
    for (const [name, value] of Object.entries(item.attrs || {})) made.setAttribute(name, value);
    if (item.text !== undefined) made.textContent = item.text;
    for (const child of item.children || []) made.appendChild(build(child, display));
    return made;
  }

  function render(part) {
    const math = document.createElementNS(MATHML, "math");
    if (part.display) math.setAttribute("display", "block");
    math.setAttribute("alttext", part.text);
    math.appendChild(build(node("mrow", part.tree), part.display));
    const box = document.createElement("span");
    // long formulas cannot wrap: they scroll inside the card instead of overflowing it
    box.className = part.display ? "math math-display" : part.text.length > 60 ? "math math-long" : "math";
    box.appendChild(math);
    return box;
  }

  return { parse, split, settled, layout, createStream, render };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = PaperMath;
}
