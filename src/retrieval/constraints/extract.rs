use super::codec::{format_number, parse_constraint_operation_json};
use super::{
    ComparisonOp, ConstraintRecord, ConstraintSource, Direction, MAX_FIELD_LEN,
    MAX_NUMERIC_ITEMS, NumericConstraint, Polarity,
};


const STRICT_NEGATION_WORDS: &[&str] = &[
    "not", "never", "cannot", "can't", "cant", "don't", "dont", "doesn't", "doesnt", "didn't",
    "didnt", "won't", "wont", "wouldn't", "wouldnt", "couldn't", "couldnt", "shouldn't",
    "shouldnt", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
    "hasn't", "hasnt", "haven't", "havent", "hadn't", "hadnt", "mustn't", "mustnt", "needn't",
    "neednt", "ain't", "aint", "nor", "neither",
];

pub fn is_strict_negation_word(word: &str) -> bool {
    STRICT_NEGATION_WORDS.contains(&word)
}

/// Returns `true` when `text` contains an explicit clause negation word (excluding
/// prepositions like `"without"` and underscore-joined identifiers like `"not_framed"`).
pub fn has_strict_negation(text: &str) -> bool {
    let normalized = text.replace('\u{2019}', "'").to_ascii_lowercase();
    let mut prev_was_start = true;
    for raw in normalized.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '\'') {
        let tok = raw.trim_matches('\'');
        if tok.is_empty() {
            continue;
        }
        if is_strict_negation_word(tok) || (prev_was_start && tok == "no") {
            return true;
        }
        prev_was_start = false;
    }
    false
}

pub(super) fn canonicalize_phrasal_operation(w1: &str, w2: &str) -> Option<&'static str> {
    match (w1, w2) {
        ("turn", "on") | ("switch", "on") | ("power", "on") => Some("enable"),
        ("turn", "off") | ("switch", "off") | ("power", "off") => Some("disable"),
        ("shut", "down") | ("shuts", "down") | ("shutting", "down") => Some("shutdown"),
        ("roll", "back") | ("rolls", "back") | ("rolled", "back") | ("rolling", "back") => {
            Some("rollback")
        }
        ("scale", "up") | ("speed", "up") | ("turn", "up") | ("ramp", "up") | ("step", "up") => {
            Some("increase")
        }
        ("scale", "down")
        | ("slow", "down")
        | ("turn", "down")
        | ("ramp", "down")
        | ("step", "down") => Some("decrease"),
        ("opt", "in") => Some("include"),
        ("opt", "out") => Some("exclude"),
        _ => None,
    }
}

pub(super) fn canonicalize_single_operation(word: &str) -> Option<&'static str> {
    match word {
        "enable" | "enables" | "enabled" | "enabling" | "activate" | "activates" | "activated"
        | "activating" => Some("enable"),
        "disable" | "disables" | "disabled" | "disabling" | "deactivate" | "deactivates"
        | "deactivated" | "deactivating" => Some("disable"),
        "install" | "installs" | "installed" | "installing" => Some("install"),
        "remove" | "removes" | "removed" | "removing" | "uninstall" | "uninstalls"
        | "uninstalled" | "uninstalling" => Some("remove"),
        "increase" | "increases" | "increased" | "increasing" | "raise" | "raises" | "raised"
        | "raising" | "boost" | "boosts" | "boosted" | "boosting" | "elevate" | "elevates"
        | "elevated" | "elevating" | "maximize" | "maximizes" | "maximized" | "maximizing"
        | "maximise" | "maximises" | "maximised" | "maximising" | "expand" | "expands"
        | "expanded" | "expanding" | "grow" | "grows" | "grew" | "growing" | "accelerate"
        | "accelerates" | "accelerated" | "accelerating" => Some("increase"),
        "decrease" | "decreases" | "decreased" | "decreasing" | "lower" | "lowers" | "lowered"
        | "lowering" | "reduce" | "reduces" | "reduced" | "reducing" | "shrink" | "shrinks"
        | "shrank" | "shrinking" | "minimize" | "minimizes" | "minimized" | "minimizing"
        | "minimise" | "minimises" | "minimised" | "minimising" | "decelerate" | "decelerates"
        | "decelerated" | "decelerating" | "throttle" | "throttles" | "throttled"
        | "throttling" => Some("decrease"),
        "copy" | "copies" | "copied" | "copying" | "clone" | "clones" | "cloned" | "cloning"
        | "sync" | "syncs" | "synced" | "syncing" | "mirror" | "mirrors" | "mirrored"
        | "mirroring" | "replicate" | "replicates" | "replicated" | "replicating" => Some("copy"),
        "move" | "moves" | "moved" | "moving" | "transfer" | "transfers" | "transferred"
        | "transferring" | "migrate" | "migrates" | "migrated" | "migrating" | "route"
        | "routes" | "routed" | "routing" => Some("transfer"),
        "buy" | "buys" | "bought" | "buying" | "purchase" | "purchases" | "purchased"
        | "purchasing" => Some("buy"),
        "sell" | "sells" | "sold" | "selling" => Some("sell"),
        "add" | "adds" | "added" | "adding" | "insert" | "inserts" | "inserted" | "inserting"
        | "append" | "appends" | "appended" | "appending" | "create" | "creates" | "created"
        | "creating" => Some("add"),
        "delete" | "deletes" | "deleted" | "deleting" | "erase" | "erases" | "erased"
        | "erasing" | "purge" | "purges" | "purged" | "purging" | "destroy" | "destroys"
        | "destroyed" | "destroying" => Some("delete"),
        "start" | "starts" | "started" | "starting" | "launch" | "launches" | "launched"
        | "launching" | "restart" | "restarts" | "restarted" | "restarting" | "resume"
        | "resumes" | "resumed" | "resuming" | "boot" | "boots" | "booted" | "booting" => {
            Some("start")
        }
        "reboot" | "reboots" | "rebooted" | "rebooting" => Some("reboot"),
        "shutdown" | "shutdowns" | "poweroff" => Some("shutdown"),
        "stop" | "stops" | "stopped" | "stopping" | "halt" | "halts" | "halted" | "halting"
        | "kill" | "kills" | "killed" | "killing" | "terminate" | "terminates" | "terminated"
        | "terminating" | "pause" | "pauses" | "paused" | "pausing" | "abort" | "aborts"
        | "aborted" | "aborting" => Some("stop"),
        "deploy" | "deploys" | "deployed" | "deploying" => Some("deploy"),
        "rollback" | "rollbacks" | "revert" | "reverts" | "reverted" | "reverting"
        | "undeploy" | "undeploys" | "undeployed" | "undeploying" => Some("rollback"),
        "upgrade" | "upgrades" | "upgraded" | "upgrading" => Some("upgrade"),
        "downgrade" | "downgrades" | "downgraded" | "downgrading" => Some("downgrade"),
        "open" | "opens" | "opened" | "opening" | "reopen" | "reopens" | "reopened"
        | "reopening" => Some("open"),
        "close" | "closes" | "closed" | "closing" => Some("close"),
        "allow" | "allows" | "allowed" | "allowing" | "permit" | "permits" | "permitted"
        | "permitting" | "accept" | "accepts" | "accepted" | "accepting" | "grant" | "grants"
        | "granted" | "granting" => Some("allow"),
        "deny" | "denies" | "denied" | "denying" | "block" | "blocks" | "blocked" | "blocking"
        | "forbid" | "forbids" | "forbade" | "forbidding" | "reject" | "rejects" | "rejected"
        | "rejecting" | "revoke" | "revokes" | "revoked" | "revoking" | "ban" | "bans"
        | "banned" | "banning" => Some("deny"),
        "lock" | "locks" | "locked" | "locking" => Some("lock"),
        "unlock" | "unlocks" | "unlocked" | "unlocking" => Some("unlock"),
        "connect" | "connects" | "connected" | "connecting" | "reconnect" | "reconnects"
        | "reconnected" | "reconnecting" | "attach" | "attaches" | "attached" | "attaching"
        | "bind" | "binds" | "bound" | "binding" | "mount" | "mounts" | "mounted" | "mounting" => {
            Some("connect")
        }
        "disconnect" | "disconnects" | "disconnected" | "disconnecting" | "detach" | "detaches"
        | "detached" | "detaching" | "unbind" | "unbinds" | "unbound" | "unbinding" | "unmount"
        | "unmounts" | "unmounted" | "unmounting" => Some("disconnect"),
        "include" | "includes" | "included" | "including" => Some("include"),
        "exclude" | "excludes" | "excluded" | "excluding" => Some("exclude"),
        "push" | "pushes" | "pushed" | "pushing" => Some("push"),
        "pull" | "pulls" | "pulled" | "pulling" => Some("pull"),
        "export" | "exports" | "exported" | "exporting" => Some("export"),
        "import" | "imports" | "imported" | "importing" => Some("import"),
        "upload" | "uploads" | "uploaded" | "uploading" => Some("upload"),
        "download" | "downloads" | "downloaded" | "downloading" => Some("download"),
        "load" | "loads" | "loaded" | "loading" => Some("load"),
        "unload" | "unloads" | "unloaded" | "unloading" => Some("unload"),
        "show" | "shows" | "showed" | "shown" | "showing" => Some("show"),
        "hide" | "hides" | "hid" | "hidden" | "hiding" => Some("hide"),
        "encrypt" | "encrypts" | "encrypted" | "encrypting" => Some("encrypt"),
        "decrypt" | "decrypts" | "decrypted" | "decrypting" => Some("decrypt"),
        "compress" | "compresses" | "compressed" | "compressing" => Some("compress"),
        "decompress" | "decompresses" | "decompressed" | "decompressing" => Some("decompress"),
        "pack" | "packs" | "packed" | "packing" => Some("pack"),
        "unpack" | "unpacks" | "unpacked" | "unpacking" => Some("unpack"),
        "keep" | "keeps" | "kept" | "keeping" | "retain" | "retains" | "retained"
        | "retaining" => Some("keep"),
        "discard" | "discards" | "discarded" | "discarding" | "prune" | "prunes" | "pruned"
        | "pruning" => Some("discard"),
        "set" | "sets" | "setting" | "assign" | "assigns" | "assigned" | "assigning"
        | "configure" | "configures" | "configured" | "configuring" => Some("set"),
        "unset" | "unsets" | "unsetting" | "clear" | "clears" | "cleared" | "clearing"
        | "reset" | "resets" | "resetting" => Some("unset"),
        "clamp" | "clamps" | "clamped" | "clamping" | "cap" | "caps" | "capped" | "capping"
        | "limit" | "limits" | "limited" | "limiting" => Some("clamp"),
        "read" | "reads" | "reading" | "inspect" | "inspects" | "inspected" | "inspecting"
        | "check" | "checks" | "checked" | "checking" => Some("read"),
        "write" | "writes" | "wrote" | "writing" | "save" | "saves" | "saved" | "saving"
        | "store" | "stores" | "stored" | "storing" => Some("write"),
        "send" | "sends" | "sent" | "sending" => Some("send"),
        "receive" | "receives" | "received" | "receiving" => Some("receive"),
        "subscribe" | "subscribes" | "subscribed" | "subscribing" => Some("subscribe"),
        "unsubscribe" | "unsubscribes" | "unsubscribed" | "unsubscribing" => Some("unsubscribe"),
        "register" | "registers" | "registered" | "registering" => Some("register"),
        "unregister" | "unregisters" | "unregistered" | "unregistering" => Some("unregister"),
        "acquire" | "acquires" | "acquired" | "acquiring" => Some("acquire"),
        "release" | "releases" | "released" | "releasing" => Some("release"),
        _ => None,
    }
}

pub(super) fn canonicalize_operation_phrase(phrase: &str) -> Option<String> {
    let parts: Vec<&str> = phrase.split_whitespace().collect();
    if parts.len() == 2 {
        if let Some(op) = canonicalize_phrasal_operation(parts[0], parts[1]) {
            return Some(op.to_owned());
        }
    }
    if parts.len() == 1 {
        if let Some(op) = canonicalize_single_operation(parts[0]) {
            return Some(op.to_owned());
        }
    }
    None
}

/// Return all canonical operations that explicitly oppose `op` in the verify gate.
pub fn opposite_operations(op: &str) -> &'static [&'static str] {
    match op {
        "enable" => &["disable"],
        "disable" => &["enable"],
        "install" => &["remove"],
        "remove" => &["install", "add"],
        "increase" => &["decrease"],
        "decrease" => &["increase"],
        "buy" => &["sell"],
        "sell" => &["buy"],
        "add" => &["delete", "remove"],
        "delete" => &["add"],
        "start" => &["stop", "shutdown"],
        "stop" => &["start", "reboot"],
        "reboot" => &["shutdown", "stop"],
        "shutdown" => &["reboot", "start"],
        "deploy" => &["rollback"],
        "rollback" => &["deploy"],
        "upgrade" => &["downgrade"],
        "downgrade" => &["upgrade"],
        "open" => &["close"],
        "close" => &["open"],
        "allow" => &["deny"],
        "deny" => &["allow"],
        "lock" => &["unlock"],
        "unlock" => &["lock"],
        "connect" => &["disconnect"],
        "disconnect" => &["connect"],
        "include" => &["exclude"],
        "exclude" => &["include"],
        "push" => &["pull"],
        "pull" => &["push"],
        "export" => &["import"],
        "import" => &["export"],
        "upload" => &["download"],
        "download" => &["upload"],
        "load" => &["unload"],
        "unload" => &["load"],
        "show" => &["hide"],
        "hide" => &["show"],
        "encrypt" => &["decrypt"],
        "decrypt" => &["encrypt"],
        "compress" => &["decompress"],
        "decompress" => &["compress"],
        "pack" => &["unpack"],
        "unpack" => &["pack"],
        "keep" => &["discard"],
        "discard" => &["keep"],
        "set" => &["unset"],
        "unset" => &["set"],
        "send" => &["receive"],
        "receive" => &["send"],
        "subscribe" => &["unsubscribe"],
        "unsubscribe" => &["subscribe"],
        "register" => &["unregister"],
        "unregister" => &["register"],
        "acquire" => &["release"],
        "release" => &["acquire"],
        _ => &[],
    }
}

/// Intern a canonical operation name to a `'static` key when it participates in
/// [`opposite_operations`]. Operations without an explicit opposite return `None`.
pub fn canonical_opposite_operation_key(op: &str) -> Option<&'static str> {
    match op {
        "enable" => Some("enable"),
        "disable" => Some("disable"),
        "install" => Some("install"),
        "remove" => Some("remove"),
        "increase" => Some("increase"),
        "decrease" => Some("decrease"),
        "buy" => Some("buy"),
        "sell" => Some("sell"),
        "add" => Some("add"),
        "delete" => Some("delete"),
        "start" => Some("start"),
        "stop" => Some("stop"),
        "reboot" => Some("reboot"),
        "shutdown" => Some("shutdown"),
        "deploy" => Some("deploy"),
        "rollback" => Some("rollback"),
        "upgrade" => Some("upgrade"),
        "downgrade" => Some("downgrade"),
        "open" => Some("open"),
        "close" => Some("close"),
        "allow" => Some("allow"),
        "deny" => Some("deny"),
        "lock" => Some("lock"),
        "unlock" => Some("unlock"),
        "connect" => Some("connect"),
        "disconnect" => Some("disconnect"),
        "include" => Some("include"),
        "exclude" => Some("exclude"),
        "push" => Some("push"),
        "pull" => Some("pull"),
        "export" => Some("export"),
        "import" => Some("import"),
        "upload" => Some("upload"),
        "download" => Some("download"),
        "load" => Some("load"),
        "unload" => Some("unload"),
        "show" => Some("show"),
        "hide" => Some("hide"),
        "encrypt" => Some("encrypt"),
        "decrypt" => Some("decrypt"),
        "compress" => Some("compress"),
        "decompress" => Some("decompress"),
        "pack" => Some("pack"),
        "unpack" => Some("unpack"),
        "keep" => Some("keep"),
        "discard" => Some("discard"),
        "set" => Some("set"),
        "unset" => Some("unset"),
        "send" => Some("send"),
        "receive" => Some("receive"),
        "subscribe" => Some("subscribe"),
        "unsubscribe" => Some("unsubscribe"),
        "register" => Some("register"),
        "unregister" => Some("unregister"),
        "acquire" => Some("acquire"),
        "release" => Some("release"),
        _ => None,
    }
}

pub fn operations_are_opposite(a: &str, b: &str) -> bool {
    a != b && opposite_operations(a).contains(&b)
}

pub(super) fn is_directional_transfer_op(op: &str) -> bool {
    matches!(
        op,
        "copy"
            | "transfer"
            | "send"
            | "export"
            | "import"
            | "push"
            | "pull"
            | "upload"
            | "download"
            | "write"
            | "load"
    )
}

// ---------------------------------------------------------------------------
// Units & conversions
// ---------------------------------------------------------------------------

pub(super) fn canonicalize_unit(raw: &str) -> Option<&'static str> {
    match raw {
        "ms" | "msec" | "msecs" | "millisecond" | "milliseconds" => Some("ms"),
        "s" | "sec" | "secs" | "second" | "seconds" => Some("s"),
        "min" | "mins" | "minute" | "minutes" => Some("min"),
        "h" | "hr" | "hrs" | "hour" | "hours" => Some("h"),
        "d" | "day" | "days" => Some("day"),
        "%" | "pct" | "percent" => Some("%"),
        "x" => Some("x"),
        "b" | "byte" | "bytes" => Some("b"),
        "kb" | "kib" => Some("kb"),
        "mb" | "mib" => Some("mb"),
        "gb" | "gib" => Some("gb"),
        "px" | "pixel" | "pixels" => Some("px"),
        "tile" | "tiles" => Some("tile"),
        "coin" | "coins" => Some("coin"),
        "calorie" | "calories" => Some("calorie"),
        "unit" | "units" => Some("unit"),
        "fps" => Some("fps"),
        "hz" => Some("hz"),
        "khz" => Some("khz"),
        "mhz" => Some("mhz"),
        "ghz" => Some("ghz"),
        "deg" | "degree" | "degrees" | "\u{00b0}" => Some("deg"),
        "c" | "\u{00b0}c" | "degc" | "celsius" => Some("c"),
        "f" | "\u{00b0}f" | "degf" | "fahrenheit" => Some("f"),
        "kelvin" | "\u{00b0}k" | "degk" => Some("k"),
        _ => None,
    }
}

pub(super) fn temperature_to_celsius(unit: &str, value: f64) -> Option<f64> {
    match unit {
        "c" => Some(value),
        "f" => Some((value - 32.0) * 5.0 / 9.0),
        "k" => Some(value - 273.15),
        _ => None,
    }
}

/// Separate-word units allowed immediately after a number.
pub(super) fn canonicalize_standalone_unit(word: &str) -> Option<&'static str> {
    canonicalize_unit(word)
}

pub(super) fn unit_scale(unit: &str) -> Option<(&'static str, f64)> {
    match unit {
        "ms" => Some(("time", 1.0)),
        "s" => Some(("time", 1_000.0)),
        "min" => Some(("time", 60_000.0)),
        "h" => Some(("time", 3_600_000.0)),
        "day" => Some(("time", 86_400_000.0)),
        "b" => Some(("bytes", 1.0)),
        "kb" => Some(("bytes", 1_024.0)),
        "mb" => Some(("bytes", 1_048_576.0)),
        "gb" => Some(("bytes", 1_073_741_824.0)),
        "hz" => Some(("freq", 1.0)),
        "khz" => Some(("freq", 1_000.0)),
        "mhz" => Some(("freq", 1_000_000.0)),
        "ghz" => Some(("freq", 1_000_000_000.0)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Deterministic constraint tokenizer & fallback extractor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub(super) enum LexToken {
    Word(String),
    Number {
        value: f64,
        attached_unit: Option<String>,
    },
    Op(ComparisonOp),
    Arrow,
    Sep,
}

pub(super) fn tokenize_constraint_text(text: &str) -> Vec<LexToken> {
    let normalized = text.replace('\u{2019}', "'");
    let chars: Vec<char> = normalized.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < len {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if matches!(ch, ';' | ',' | '\n') {
            out.push(LexToken::Sep);
            i += 1;
            continue;
        }
        if ch == '.' && !chars.get(i + 1).is_some_and(char::is_ascii_digit) {
            out.push(LexToken::Sep);
            i += 1;
            continue;
        }

        // Two-character operators and arrows.
        if i + 1 < len {
            let next = chars[i + 1];
            match (ch, next) {
                ('-', '>') | ('=', '>') => {
                    out.push(LexToken::Arrow);
                    i += 2;
                    continue;
                }
                ('<', '=') => {
                    out.push(LexToken::Op(ComparisonOp::Le));
                    i += 2;
                    continue;
                }
                ('>', '=') => {
                    out.push(LexToken::Op(ComparisonOp::Ge));
                    i += 2;
                    continue;
                }
                ('!', '=') | ('<', '>') => {
                    out.push(LexToken::Op(ComparisonOp::Ne));
                    i += 2;
                    continue;
                }
                ('=', '=') => {
                    out.push(LexToken::Op(ComparisonOp::Eq));
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Single-character comparison operators.
        match ch {
            '<' => {
                out.push(LexToken::Op(ComparisonOp::Lt));
                i += 1;
                continue;
            }
            '>' => {
                out.push(LexToken::Op(ComparisonOp::Gt));
                i += 1;
                continue;
            }
            '=' => {
                out.push(LexToken::Op(ComparisonOp::Eq));
                i += 1;
                continue;
            }
            _ => {}
        }

        // Signed or unsigned number (only when leading +/- is not preceded by an identifier char).
        let prev_is_ident = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
        let starts_signed_num = matches!(ch, '-' | '+')
            && !prev_is_ident
            && chars.get(i + 1).is_some_and(char::is_ascii_digit);
        let starts_unsigned_num = ch.is_ascii_digit() && !prev_is_ident;

        if starts_signed_num || starts_unsigned_num {
            let start = i;
            if matches!(ch, '-' | '+') {
                i += 1;
            }
            while i < len && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < len && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                while i < len && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_str: String = chars[start..i].iter().collect();

            // Check for an attached unit suffix like `30s`, `120ms`, `50%`, `1.5x`, `100°C`.
            let suffix_start = i;
            if i < len && chars[i] == '%' {
                i += 1;
            } else if i < len && chars[i] == '\u{00b0}' {
                i += 1;
                while i < len && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else {
                while i < len && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
            let suffix_raw: String = chars[suffix_start..i]
                .iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();

            if !suffix_raw.is_empty() && canonicalize_unit(&suffix_raw).is_none() {
                // Unknown alphanumeric tail (e.g. `100abc` or `2nd`) -> emit as word token.
                let mut combined = num_str.to_ascii_lowercase();
                combined.push_str(&suffix_raw);
                out.push(LexToken::Word(combined));
                continue;
            }

            if let Ok(parsed) = num_str.parse::<f64>() {
                let value = if parsed == 0.0 { 0.0 } else { parsed };
                let attached_unit = if suffix_raw.is_empty() {
                    None
                } else {
                    canonicalize_unit(&suffix_raw).map(str::to_owned)
                };
                out.push(LexToken::Number {
                    value,
                    attached_unit,
                });
            }
            continue;
        }

        // Word / identifier token (preserves `_`, `'`, and internal `-` like `libssl-dev`).
        if ch.is_alphanumeric() || ch == '_' {
            let start = i;
            i += 1;
            while i < len {
                let c = chars[i];
                let is_ident_char = c.is_alphanumeric()
                    || c == '_'
                    || c == '\''
                    || (c == '-' && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric()));
                if is_ident_char {
                    i += 1;
                } else {
                    break;
                }
            }
            let word: String = chars[start..i]
                .iter()
                .collect::<String>()
                .trim_matches('\'')
                .to_lowercase();
            if !word.is_empty() {
                out.push(LexToken::Word(word));
            }
            continue;
        }

        i += 1;
    }

    out
}

pub(super) fn is_leading_aux_word(word: &str) -> bool {
    matches!(
        word,
        "do" | "does"
            | "did"
            | "must"
            | "should"
            | "can"
            | "will"
            | "would"
            | "could"
            | "may"
            | "might"
            | "always"
            | "please"
            | "to"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "the"
            | "a"
            | "an"
    )
}

pub(super) fn is_phrase_boundary_word(word: &str) -> bool {
    matches!(
        word,
        "to" | "from"
            | "into"
            | "onto"
            | "in"
            | "on"
            | "at"
            | "for"
            | "with"
            | "by"
            | "of"
            | "when"
            | "if"
            | "while"
            | "after"
            | "before"
            | "so"
            | "because"
            | "then"
            | "via"
            | "during"
            | "between"
            | "without"
            | "under"
            | "over"
            | "above"
            | "below"
            | "less"
            | "more"
            | "greater"
    )
}

pub(super) fn clean_phrase_words(words: &[&str]) -> Option<String> {
    let mut start = 0usize;
    while start < words.len() && matches!(words[start], "the" | "a" | "an" | "my" | "our" | "their")
    {
        start += 1;
    }
    let slice = &words[start..];
    if slice.is_empty() {
        return None;
    }
    let joined = slice.join(" ");
    if joined.len() > MAX_FIELD_LEN {
        None
    } else {
        Some(joined)
    }
}

fn is_subordinate_lead_word(word: &str) -> bool {
    matches!(
        word,
        "before"
            | "after"
            | "when"
            | "if"
            | "while"
            | "once"
            | "until"
            | "unless"
            | "during"
    )
}

fn is_always_inhibitory_verb(word: &str) -> bool {
    matches!(
        word,
        "avoid"
            | "avoids"
            | "avoided"
            | "avoiding"
            | "skip"
            | "skips"
            | "skipped"
            | "skipping"
            | "omit"
            | "omits"
            | "omitted"
            | "omitting"
            | "refrain"
            | "refrains"
            | "refrained"
            | "refraining"
    )
}

fn is_cessation_verb(word: &str) -> bool {
    matches!(
        word,
        "stop"
            | "stops"
            | "stopped"
            | "stopping"
            | "cease"
            | "ceases"
            | "ceased"
            | "ceasing"
            | "quit"
            | "quits"
            | "quitting"
            | "discontinue"
            | "discontinues"
            | "discontinued"
            | "discontinuing"
    )
}

fn is_prohibition_verb(word: &str) -> bool {
    matches!(
        word,
        "forbid"
            | "forbids"
            | "forbade"
            | "forbidding"
            | "prohibit"
            | "prohibits"
            | "prohibited"
            | "prohibiting"
            | "prevent"
            | "prevents"
            | "prevented"
            | "preventing"
    )
}

fn is_gerund_action(word: &str) -> bool {
    if !word.ends_with("ing") || word.len() < 5 {
        return false;
    }
    if canonicalize_single_operation(word).is_some() {
        return true;
    }
    !matches!(
        word,
        "thing"
            | "string"
            | "spring"
            | "morning"
            | "evening"
            | "nothing"
            | "something"
            | "anything"
            | "everything"
            | "ceiling"
            | "building"
            | "warning"
            | "setting"
            | "staging"
            | "routing"
            | "billing"
            | "shipping"
            | "listing"
            | "meeting"
            | "hearing"
            | "meaning"
            | "feeling"
    )
}

struct ClauseOpResult {
    operation: Option<String>,
    op_idx: Option<usize>,
    strict_negated: bool,
    verb_negated: bool,
}

fn scan_clause_operation(tokens: &[LexToken], start: usize, end: usize) -> ClauseOpResult {
    let mut strict_negated = false;
    let mut verb_negated = false;
    let mut idx = start;
    while idx < end {
        match &tokens[idx] {
            LexToken::Word(w) => {
                if is_strict_negation_word(w) || (idx == start && w == "no") {
                    strict_negated = true;
                    idx += 1;
                    continue;
                }
                if is_leading_aux_word(w) {
                    idx += 1;
                    continue;
                }
                if is_always_inhibitory_verb(w) {
                    verb_negated = !verb_negated;
                    idx += 1;
                    if w.starts_with("refrain")
                        && idx < end
                        && matches!(&tokens[idx], LexToken::Word(next) if next == "from")
                    {
                        idx += 1;
                    }
                    continue;
                }
                if is_cessation_verb(w) {
                    if idx + 1 < end
                        && matches!(&tokens[idx + 1], LexToken::Word(next) if is_gerund_action(next))
                    {
                        verb_negated = !verb_negated;
                        idx += 1;
                        continue;
                    }
                }
                if is_prohibition_verb(w) {
                    let mut look = idx + 1;
                    if look < end && matches!(&tokens[look], LexToken::Word(next) if next == "from")
                    {
                        look += 1;
                    }
                    if look < end
                        && matches!(&tokens[look], LexToken::Word(next) if is_gerund_action(next))
                    {
                        verb_negated = !verb_negated;
                        idx = look;
                        continue;
                    }
                }
                if idx + 1 < end {
                    if let LexToken::Word(w2) = &tokens[idx + 1] {
                        if let Some(op) = canonicalize_phrasal_operation(w, w2) {
                            return ClauseOpResult {
                                operation: Some(op.to_owned()),
                                op_idx: Some(idx + 1),
                                strict_negated,
                                verb_negated,
                            };
                        }
                    }
                }
                if let Some(op) = canonicalize_single_operation(w) {
                    return ClauseOpResult {
                        operation: Some(op.to_owned()),
                        op_idx: Some(idx),
                        strict_negated,
                        verb_negated,
                    };
                }
                idx += 1;
            }
            _ => idx += 1,
        }
    }
    ClauseOpResult {
        operation: None,
        op_idx: None,
        strict_negated,
        verb_negated,
    }
}

fn split_token_clauses(tokens: &[LexToken]) -> Vec<(usize, usize)> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        if matches!(tok, LexToken::Sep) {
            if start < idx {
                clauses.push((start, idx));
            }
            start = idx + 1;
        }
    }
    if start < tokens.len() {
        clauses.push((start, tokens.len()));
    }
    clauses
}

fn clause_is_subordinate(tokens: &[LexToken], start: usize, end: usize) -> bool {
    for idx in start..end {
        if let LexToken::Word(w) = &tokens[idx] {
            if is_subordinate_lead_word(w) {
                return true;
            }
            if canonicalize_single_operation(w).is_some()
                || is_always_inhibitory_verb(w)
                || is_cessation_verb(w)
                || is_prohibition_verb(w)
            {
                return false;
            }
            if idx + 1 < end {
                if let LexToken::Word(w2) = &tokens[idx + 1] {
                    if canonicalize_phrasal_operation(w, w2).is_some() {
                        return false;
                    }
                }
            }
        }
    }
    false
}

fn extract_operation_and_negation(tokens: &[LexToken]) -> ClauseOpResult {
    let clauses = split_token_clauses(tokens);
    if clauses.is_empty() {
        return ClauseOpResult {
            operation: None,
            op_idx: None,
            strict_negated: false,
            verb_negated: false,
        };
    }

    let mut ordered_indices: Vec<usize> = Vec::with_capacity(clauses.len());
    let mut subordinate_indices: Vec<usize> = Vec::new();
    for (idx, &(start, end)) in clauses.iter().enumerate() {
        if clauses.len() >= 2 && clause_is_subordinate(tokens, start, end) {
            subordinate_indices.push(idx);
        } else {
            ordered_indices.push(idx);
        }
    }
    ordered_indices.extend(subordinate_indices);

    let mut fallback_negated: Option<ClauseOpResult> = None;
    for c_idx in ordered_indices {
        let (start, end) = clauses[c_idx];
        let res = scan_clause_operation(tokens, start, end);
        if res.operation.is_some() {
            return res;
        }
        if (res.verb_negated || res.strict_negated) && fallback_negated.is_none() {
            fallback_negated = Some(res);
        }
    }

    fallback_negated.unwrap_or(ClauseOpResult {
        operation: None,
        op_idx: None,
        strict_negated: false,
        verb_negated: false,
    })
}

fn collect_endpoint(tokens: &[LexToken], start: usize) -> Option<(String, usize)> {
    let mut words: Vec<&str> = Vec::new();
    let mut i = start;
    while i < tokens.len() && words.len() < 4 {
        match &tokens[i] {
            LexToken::Word(w) => {
                if matches!(
                    w.as_str(),
                    "to" | "into"
                        | "onto"
                        | "from"
                        | "on"
                        | "in"
                        | "at"
                        | "by"
                        | "about"
                        | "under"
                        | "over"
                        | "without"
                        | "within"
                        | "between"
                        | "through"
                        | "across"
                        | "using"
                        | "unless"
                        | "until"
                        | "once"
                        | "as"
                        | "or"
                        | "but"
                        | "and"
                        | "then"
                        | "when"
                        | "if"
                        | "while"
                        | "after"
                        | "before"
                        | "because"
                        | "so"
                        | "with"
                        | "for"
                        | "via"
                        | "during"
                ) {
                    break;
                }
                words.push(w.as_str());
                i += 1;
            }
            _ => break,
        }
    }
    clean_phrase_words(&words).map(|phrase| (phrase, i))
}

fn extract_direction(tokens: &[LexToken], operation: Option<&str>, op_idx: Option<usize>) -> Option<Direction> {
    // Pattern 1: `<from> -> <to>` or `<from> => <to>`
    if let Some(arrow_pos) = tokens.iter().position(|t| matches!(t, LexToken::Arrow)) {
        let mut left_words: Vec<&str> = Vec::new();
        let mut back = arrow_pos;
        while back > 0 && left_words.len() < 4 {
            back -= 1;
            match &tokens[back] {
                LexToken::Word(w) => {
                    if is_leading_aux_word(w) || is_strict_negation_word(w) {
                        break;
                    }
                    if canonicalize_single_operation(w).is_some() && !left_words.is_empty() {
                        break;
                    }
                    left_words.push(w.as_str());
                }
                _ => break,
            }
        }
        left_words.reverse();
        let source = clean_phrase_words(&left_words);
        let target = collect_endpoint(tokens, arrow_pos + 1).map(|(p, _)| p);
        if source.is_some() && target.is_some() {
            return Some(Direction { source, target });
        }
    }

    // Pattern 2: `from <source> (to|into|onto) <target>`
    for (i, tok) in tokens.iter().enumerate() {
        if matches!(tok, LexToken::Word(w) if w == "from") {
            if let Some((source, next_i)) = collect_endpoint(tokens, i + 1) {
                if matches!(
                    tokens.get(next_i),
                    Some(LexToken::Word(w)) if matches!(w.as_str(), "to" | "into" | "onto")
                ) {
                    if let Some((target, _)) = collect_endpoint(tokens, next_i + 1) {
                        return Some(Direction {
                            source: Some(source),
                            target: Some(target),
                        });
                    }
                }
            }
        }
    }

    // Pattern 2b: `(to|into|onto) <target> from <source>`
    for (i, tok) in tokens.iter().enumerate() {
        let LexToken::Word(prep) = tok else {
            continue;
        };
        if !matches!(prep.as_str(), "to" | "into" | "onto") {
            continue;
        }
        if prep == "to" && !operation.is_some_and(is_directional_transfer_op) {
            // Avoid mistaking infinitive clauses (`to prevent X from Y`) for directions.
            if let Some(LexToken::Word(next_w)) = tokens.get(i + 1) {
                if is_leading_aux_word(next_w)
                    || is_always_inhibitory_verb(next_w)
                    || is_prohibition_verb(next_w)
                    || canonicalize_single_operation(next_w).is_some()
                {
                    continue;
                }
            }
        }
        if let Some((target, next_i)) = collect_endpoint(tokens, i + 1) {
            if matches!(tokens.get(next_i), Some(LexToken::Word(w)) if w == "from") {
                if let Some((source, _)) = collect_endpoint(tokens, next_i + 1) {
                    return Some(Direction {
                        source: Some(source),
                        target: Some(target),
                    });
                }
            }
        }
    }

    // Pattern 3: `<transfer_op> <source> (to|into|onto) <target>`
    if let (Some(op), Some(o_idx)) = (operation, op_idx) {
        if is_directional_transfer_op(op) {
            if let Some((source, next_i)) = collect_endpoint(tokens, o_idx + 1) {
                if !matches!(source.as_str(), "adjacent" | "next" | "close" | "near")
                    && matches!(
                        tokens.get(next_i),
                        Some(LexToken::Word(w)) if matches!(w.as_str(), "to" | "into" | "onto")
                    )
                {
                    if let Some((target, _)) = collect_endpoint(tokens, next_i + 1) {
                        return Some(Direction {
                            source: Some(source),
                            target: Some(target),
                        });
                    }
                }
            }
        }
    }

    None
}

pub(super) fn word_operator_before(tokens: &[LexToken], num_idx: usize, operation: Option<&str>) -> Option<ComparisonOp> {
    if num_idx == 0 {
        return None;
    }
    if let LexToken::Op(op) = tokens[num_idx - 1] {
        return Some(op);
    }

    // Look back 1 to 4 words for phrasing like "less than", "at most", "greater than or equal to".
    let w1 = match tokens.get(num_idx - 1) {
        Some(LexToken::Word(w)) => w.as_str(),
        _ => return None,
    };
    let w2 = num_idx
        .checked_sub(2)
        .and_then(|idx| match tokens.get(idx) {
            Some(LexToken::Word(w)) => Some(w.as_str()),
            _ => None,
        });
    let w3 = num_idx
        .checked_sub(3)
        .and_then(|idx| match tokens.get(idx) {
            Some(LexToken::Word(w)) => Some(w.as_str()),
            _ => None,
        });

    match (w3, w2, w1) {
        (Some("no"), Some("more"), "than") => return Some(ComparisonOp::Le),
        (Some("no"), Some("less"), "than") => return Some(ComparisonOp::Ge),
        (Some("not"), Some("equal"), "to") => return Some(ComparisonOp::Ne),
        (_, Some("less"), "than") => return Some(ComparisonOp::Lt),
        (_, Some("greater"), "than") | (_, Some("more"), "than") => return Some(ComparisonOp::Gt),
        (_, Some("at"), "most") | (_, Some("up"), "to") => return Some(ComparisonOp::Le),
        (_, Some("at"), "least") => return Some(ComparisonOp::Ge),
        (_, Some("equal"), "to") => return Some(ComparisonOp::Eq),
        _ => {}
    }

    match w1 {
        "below" | "under" => Some(ComparisonOp::Lt),
        "above" | "over" | "beyond" | "exceeding" => Some(ComparisonOp::Gt),
        "equals" => Some(ComparisonOp::Eq),
        "to" | "at" if matches!(operation, Some("set" | "clamp")) => Some(ComparisonOp::Eq),
        _ => None,
    }
}

pub(super) fn standalone_unit_after(tokens: &[LexToken], num_idx: usize) -> Option<(&'static str, usize)> {
    let LexToken::Word(w1) = tokens.get(num_idx + 1)? else {
        return None;
    };
    if matches!(w1.as_str(), "deg" | "degree" | "degrees") {
        if let Some(LexToken::Word(w2)) = tokens.get(num_idx + 2) {
            if let Some(temp_u) = canonicalize_standalone_unit(w2) {
                if matches!(temp_u, "c" | "f" | "k") {
                    return Some((temp_u, 2));
                }
            }
        }
    }
    canonicalize_standalone_unit(w1).map(|u| (u, 1))
}

pub(super) fn extract_numeric(tokens: &[LexToken], operation: Option<&str>) -> Vec<NumericConstraint> {
    let mut out = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        let LexToken::Number {
            value,
            attached_unit,
        } = tok
        else {
            continue;
        };
        if out.len() >= MAX_NUMERIC_ITEMS {
            break;
        }
        let op = word_operator_before(tokens, idx, operation);
        let unit = attached_unit
            .clone()
            .or_else(|| standalone_unit_after(tokens, idx).map(|(u, _)| u.to_owned()));
        out.push(NumericConstraint {
            op,
            value: *value,
            unit,
        });
    }
    out
}

fn extract_property(
    tokens: &[LexToken],
    operation: Option<&str>,
    op_idx: Option<usize>,
    direction: Option<&Direction>,
) -> Option<String> {
    // 1. If a symbolic comparison operator appears, take up to 3 words immediately before it.
    if let Some(cmp_idx) = tokens.iter().position(|t| matches!(t, LexToken::Op(_))) {
        let stop_at = op_idx.map(|i| i + 1).unwrap_or(0);
        let mut words: Vec<&str> = Vec::new();
        let mut back = cmp_idx;
        while back > stop_at && words.len() < 3 {
            back -= 1;
            match &tokens[back] {
                LexToken::Word(w) => {
                    if is_leading_aux_word(w) || is_strict_negation_word(w) {
                        break;
                    }
                    words.push(w.as_str());
                }
                _ => break,
            }
        }
        words.reverse();
        if let Some(prop) = clean_phrase_words(&words) {
            return Some(prop);
        }
    }

    // 2. If a direction already owns the operands of a copy/transfer, leave property unknown
    //    unless explicitly named elsewhere.
    if direction.is_some() && operation.is_some_and(is_directional_transfer_op) {
        return None;
    }

    // 3. After the operation verb, take up to 4 words before the next preposition / boundary.
    if let Some(o_idx) = op_idx {
        let mut words: Vec<&str> = Vec::new();
        let mut i = o_idx + 1;
        while i < tokens.len() && words.len() < 4 {
            match &tokens[i] {
                LexToken::Word(w) => {
                    if is_phrase_boundary_word(w) {
                        break;
                    }
                    words.push(w.as_str());
                    i += 1;
                }
                _ => break,
            }
        }
        if let Some(prop) = clean_phrase_words(&words) {
            return Some(prop);
        }
    }

    None
}

/// Deterministically extract a [`ConstraintRecord`] from `(situation, action, text)`
/// with zero LLM calls. Unknown fields remain explicitly `None` / empty.
pub fn extract_constraint(situation: &str, action: &str, text: &str) -> ConstraintRecord {
    let act_trimmed = action.trim();
    let sit_trimmed = situation.trim();
    let (primary, from_action) = if !act_trimmed.is_empty() {
        (act_trimmed, true)
    } else if !sit_trimmed.is_empty() {
        (sit_trimmed, false)
    } else {
        (text.trim(), false)
    };

    if primary.is_empty() {
        return ConstraintRecord::default();
    }

    let tokens = tokenize_constraint_text(primary);
    let op_res = extract_operation_and_negation(&tokens);
    let operation = op_res.operation;
    let op_idx = op_res.op_idx;
    let direction = extract_direction(&tokens, operation.as_deref(), op_idx);
    let numeric = extract_numeric(&tokens, operation.as_deref());
    let property = extract_property(&tokens, operation.as_deref(), op_idx, direction.as_ref());

    let strict_negated = if operation.is_some() || op_res.verb_negated {
        op_res.strict_negated
    } else {
        has_strict_negation(primary)
    };
    let negated = strict_negated ^ op_res.verb_negated;
    let has_explicit_directive = tokens.iter().any(|t| {
        matches!(
            t,
            LexToken::Word(w) if matches!(w.as_str(), "always" | "must" | "should")
        )
    });
    let has_numeric_op = numeric.iter().any(|n| n.op.is_some());

    let polarity = if negated {
        Some(Polarity::DoNot)
    } else if from_action
        || operation.is_some()
        || direction.is_some()
        || has_numeric_op
        || has_explicit_directive
        || (strict_negated && op_res.verb_negated)
    {
        Some(Polarity::Do)
    } else {
        None
    };

    ConstraintRecord {
        operation,
        property,
        direction,
        polarity,
        numeric,
        source: ConstraintSource::Extracted,
    }
}

// ---------------------------------------------------------------------------
// Unified Verify Gate
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Operation-index extraction & opposite-operation context support
// ---------------------------------------------------------------------------

/// Deterministically extract only the canonical operation from a single text clause.
pub fn extract_operation_from_text(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let tokens = tokenize_constraint_text(trimmed);
    extract_operation_and_negation(&tokens).operation
}

fn push_unique_op_key(slots: &mut [Option<&'static str>; 2], op: Option<&str>) {
    let Some(key) = op.and_then(canonical_opposite_operation_key) else {
        return;
    };
    if slots[0] == Some(key) || slots[1] == Some(key) {
        return;
    }
    if slots[0].is_none() {
        slots[0] = Some(key);
    } else if slots[1].is_none() {
        slots[1] = Some(key);
    }
}

/// Derive the invertible canonical operations to index for an event whose primary
/// [`ConstraintRecord`] is already known (write path).
pub fn indexed_operations_from_constraint(
    constraint: &ConstraintRecord,
    situation: &str,
    action: &str,
) -> [Option<&'static str>; 2] {
    let mut ops = [None; 2];
    push_unique_op_key(&mut ops, constraint.operation.as_deref());
    if !action.trim().is_empty() && !situation.trim().is_empty() {
        let sit_op = extract_operation_from_text(situation);
        push_unique_op_key(&mut ops, sit_op.as_deref());
    }
    ops
}

/// Derive the invertible canonical operations to index from stored SQLite fields
/// (rebuild, open-time metadata load, and journal catch-up).
pub fn resolve_indexed_operations(
    constraint_json: &str,
    situation: &str,
    action: &str,
    text: &str,
) -> [Option<&'static str>; 2] {
    let mut ops = [None; 2];
    let primary_op = if !constraint_json.is_empty() {
        parse_constraint_operation_json(constraint_json)
    } else {
        let act_trimmed = action.trim();
        let sit_trimmed = situation.trim();
        let primary = if !act_trimmed.is_empty() {
            act_trimmed
        } else if !sit_trimmed.is_empty() {
            sit_trimmed
        } else {
            text.trim()
        };
        extract_operation_from_text(primary)
    };
    push_unique_op_key(&mut ops, primary_op.as_deref());
    if !action.trim().is_empty() && !situation.trim().is_empty() {
        let sit_op = extract_operation_from_text(situation);
        push_unique_op_key(&mut ops, sit_op.as_deref());
    }
    ops
}

/// Return the deduplicated list of matching canonical operation keys to query in the
/// operation index for a compiled fetch request.
pub fn query_same_operations(
    constraint: &ConstraintRecord,
    situation: &str,
    action: &str,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut add_op = |op: &str| {
        if let Some(key) = canonical_opposite_operation_key(op) {
            if !out.contains(&key) {
                out.push(key);
            }
        }
    };
    if let Some(op) = constraint.operation.as_deref() {
        add_op(op);
    }
    if !action.trim().is_empty() && !situation.trim().is_empty() {
        if let Some(sit_op) = extract_operation_from_text(situation) {
            add_op(&sit_op);
        }
    }
    out
}

/// Return the deduplicated list of opposing canonical operation keys to query in the
/// operation index for a compiled fetch request.
pub fn query_opposite_operations(
    constraint: &ConstraintRecord,
    situation: &str,
    action: &str,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut add_opposites = |op: &str| {
        for &opp in opposite_operations(op) {
            if !out.contains(&opp) {
                out.push(opp);
            }
        }
    };
    if let Some(op) = constraint.operation.as_deref() {
        add_opposites(op);
    }
    if !action.trim().is_empty() && !situation.trim().is_empty() {
        if let Some(sit_op) = extract_operation_from_text(situation) {
            add_opposites(&sit_op);
        }
    }
    out
}

pub(super) fn is_context_stop_word(word: &str) -> bool {
    matches!(
        word,
        "the" | "a"
            | "an"
            | "on"
            | "in"
            | "at"
            | "of"
            | "to"
            | "for"
            | "by"
            | "with"
            | "from"
            | "into"
            | "onto"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "can"
            | "could"
            | "may"
            | "might"
            | "must"
            | "please"
            | "always"
            | "just"
            | "now"
            | "then"
            | "also"
            | "and"
            | "or"
            | "but"
            | "if"
            | "when"
            | "while"
            | "where"
            | "what"
            | "who"
            | "how"
            | "why"
            | "this"
            | "that"
            | "these"
            | "those"
            | "it"
            | "its"
            | "my"
            | "our"
            | "your"
            | "their"
            | "no"
            | "yes"
            | "so"
            | "than"
            | "during"
            | "before"
            | "after"
    )
}

fn push_unique_str(out: &mut Vec<String>, token: String) {
    if !token.is_empty() && !out.iter().any(|existing| existing == &token) {
        out.push(token);
    }
}

fn extract_property_tokens(prop: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in prop.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
        if !raw.is_empty() && !is_context_stop_word(raw) {
            push_unique_str(&mut out, raw.to_owned());
        }
    }
    out
}

fn append_remaining_context_tokens(text: &str, active_ops: &[&str], out: &mut Vec<String>) {
    if text.trim().is_empty() {
        return;
    }
    let tokens = tokenize_constraint_text(text);
    let len = tokens.len();
    let mut i = 0usize;
    while i < len {
        match &tokens[i] {
            LexToken::Word(w) => {
                if i + 1 < len {
                    if let LexToken::Word(w2) = &tokens[i + 1] {
                        if let Some(op) = canonicalize_phrasal_operation(w, w2) {
                            if active_ops.contains(&op) {
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                if let Some(op) = canonicalize_single_operation(w) {
                    if active_ops.contains(&op) {
                        i += 1;
                        continue;
                    }
                }
                if is_strict_negation_word(w)
                    || is_context_stop_word(w)
                    || is_always_inhibitory_verb(w)
                    || is_prohibition_verb(w)
                {
                    i += 1;
                    continue;
                }
                for sub in w.split(|c: char| !c.is_alphanumeric()) {
                    if !sub.is_empty() && !is_context_stop_word(sub) {
                        push_unique_str(out, sub.to_owned());
                    }
                }
                i += 1;
            }
            LexToken::Number {
                value,
                attached_unit,
            } => {
                let mut tok = format_number(*value);
                if let Some(unit) = attached_unit {
                    tok.push_str(unit);
                }
                push_unique_str(out, tok);
                i += 1;
            }
            _ => i += 1,
        }
    }
}

fn count_token_overlap(a: &[String], b: &[String]) -> usize {
    a.iter().filter(|tok| b.iter().any(|bt| bt == *tok)).count()
}

fn any_shared_token_in_prop(a: &[String], b: &[String], prop_tokens: &[String]) -> bool {
    if prop_tokens.is_empty() {
        return false;
    }
    a.iter()
        .any(|tok| b.iter().any(|bt| bt == tok) && prop_tokens.iter().any(|pt| pt == tok))
}

fn token_sets_support_opposite(
    q_tokens: &[String],
    m_tokens: &[String],
    m_prop_tokens: &[String],
) -> bool {
    if q_tokens.is_empty() || m_tokens.is_empty() {
        return false;
    }
    let ov = count_token_overlap(q_tokens, m_tokens);
    if ov == 0 {
        return false;
    }
    if q_tokens.len() == 1 {
        return any_shared_token_in_prop(q_tokens, m_tokens, m_prop_tokens) || m_tokens.len() <= 8;
    }
    if ov * 3 >= q_tokens.len() * 2 {
        return true;
    }
    ov >= 2 && ov * 3 >= m_tokens.len() * 2
}

/// Decide whether the remaining context (after removing the opposing operation verbs)
/// supports surfacing a candidate from the opposite-operation index as a weak warning.
///
/// - When `subject_matched` is true, explicit subject equality anchors the pair unless
///   both sides name disjoint properties and share no remaining context tokens.
/// - For unanchored / non-subject-matched queries, non-empty overlapping context and
///   compatible properties are required so unrelated instructions still abstain.
#[allow(clippy::too_many_arguments)]
pub fn opposite_operation_context_supported(
    query_constraint: &ConstraintRecord,
    query_situation: &str,
    query_action: &str,
    query_subject: &str,
    cand_constraint: &ConstraintRecord,
    cand_situation: &str,
    cand_action: &str,
    cand_subject: &str,
    subject_matched: bool,
) -> bool {
    let mut q_ops_owned: Vec<String> = Vec::with_capacity(2);
    if let Some(op) = query_constraint.operation.as_deref() {
        q_ops_owned.push(op.to_owned());
    }
    if !query_action.trim().is_empty() && !query_situation.trim().is_empty() {
        if let Some(sit_op) = extract_operation_from_text(query_situation) {
            if !q_ops_owned.contains(&sit_op) {
                q_ops_owned.push(sit_op);
            }
        }
    }
    let q_ops: Vec<&str> = q_ops_owned.iter().map(String::as_str).collect();

    let mut c_ops_owned: Vec<String> = Vec::with_capacity(2);
    if let Some(op) = cand_constraint.operation.as_deref() {
        c_ops_owned.push(op.to_owned());
    }
    if !cand_action.trim().is_empty() && !cand_situation.trim().is_empty() {
        if let Some(sit_op) = extract_operation_from_text(cand_situation) {
            if !c_ops_owned.contains(&sit_op) {
                c_ops_owned.push(sit_op);
            }
        }
    }
    let c_ops: Vec<&str> = c_ops_owned.iter().map(String::as_str).collect();

    let q_prop_tokens = query_constraint
        .property
        .as_deref()
        .map(extract_property_tokens)
        .unwrap_or_default();
    let m_prop_tokens = cand_constraint
        .property
        .as_deref()
        .map(extract_property_tokens)
        .unwrap_or_default();

    let mut q_all: Vec<String> = Vec::new();
    append_remaining_context_tokens(query_situation, &q_ops, &mut q_all);
    append_remaining_context_tokens(query_action, &q_ops, &mut q_all);
    if !query_subject.trim().is_empty() {
        for sub in query_subject
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
        {
            if !sub.is_empty() && !is_context_stop_word(sub) {
                push_unique_str(&mut q_all, sub.to_owned());
            }
        }
    }

    let mut m_all: Vec<String> = Vec::new();
    append_remaining_context_tokens(cand_situation, &c_ops, &mut m_all);
    append_remaining_context_tokens(cand_action, &c_ops, &mut m_all);
    if !cand_subject.trim().is_empty() {
        for sub in cand_subject
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
        {
            if !sub.is_empty() && !is_context_stop_word(sub) {
                push_unique_str(&mut m_all, sub.to_owned());
            }
        }
    }

    if !q_prop_tokens.is_empty() && !m_prop_tokens.is_empty() {
        let prop_ov = count_token_overlap(&q_prop_tokens, &m_prop_tokens);
        if subject_matched {
            if prop_ov == 0 && count_token_overlap(&q_all, &m_all) == 0 {
                return false;
            }
            return true;
        }
        let min_len = q_prop_tokens.len().min(m_prop_tokens.len());
        if prop_ov < min_len {
            return false;
        }
    } else if subject_matched {
        return true;
    }

    if token_sets_support_opposite(&q_all, &m_all, &m_prop_tokens) {
        return true;
    }

    // When one side separates situation/action and the other is a single untagged clause,
    // allow the primary action clause alone to establish context support.
    if query_action.trim().is_empty() != cand_action.trim().is_empty() {
        let q_primary_src = if !query_action.trim().is_empty() {
            query_action
        } else {
            query_situation
        };
        let m_primary_src = if !cand_action.trim().is_empty() {
            cand_action
        } else {
            cand_situation
        };
        let mut q_primary = Vec::new();
        append_remaining_context_tokens(q_primary_src, &q_ops, &mut q_primary);
        let mut m_primary = Vec::new();
        append_remaining_context_tokens(m_primary_src, &c_ops, &mut m_primary);
        if token_sets_support_opposite(&q_primary, &m_primary, &m_prop_tokens) {
            return true;
        }
    }

    false
}

