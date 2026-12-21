/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl/parser.h"
#include "dsl/compare.h"
#include <ctype.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *source;
    const char *current;
    int line;
    int column;
    int indent_stack[32];  /* Stack of indentation levels */
    int indent_depth;      /* Current depth in indent stack */
    bool allow_docstring;  /* Only the first statement of the function body */
    me_dsl_semantic_profile semantic_profile;
    bool allow_annotations;
} me_dsl_lexer;

static void dsl_set_error(me_dsl_error *error, int line, int column, const char *message) {
    if (!error) {
        return;
    }
    error->line = line;
    error->column = column;
    snprintf(error->message, sizeof(error->message), "%s", message ? message : "parse error");
}

static void lexer_init(me_dsl_lexer *lex, const char *source) {
    lex->source = source ? source : "";
    lex->current = lex->source;
    lex->line = 1;
    lex->column = 1;
    lex->indent_stack[0] = 0;  /* Base indentation is 0 */
    lex->indent_depth = 0;
    lex->allow_docstring = false;
}

static void lexer_advance(me_dsl_lexer *lex) {
    if (!lex->current || !*lex->current) {
        return;
    }
    if (*lex->current == '\n') {
        lex->line++;
        lex->column = 1;
    }
    else {
        lex->column++;
    }
    lex->current++;
}

/* Skip spaces and tabs only (not newlines) */
static void lexer_skip_space(me_dsl_lexer *lex) {
    while (*lex->current) {
        char c = *lex->current;
        if (c == ' ' || c == '\t' || c == '\r') {
            lexer_advance(lex);
            continue;
        }
        break;
    }
}

/* Skip comment starting with # until end of line */
static void lexer_skip_comment(me_dsl_lexer *lex) {
    if (*lex->current == '#') {
        while (*lex->current && *lex->current != '\n') {
            lexer_advance(lex);
        }
    }
}

/* Skip whitespace, newlines, and comments between statements at same level */
static void lexer_skip_separators(me_dsl_lexer *lex) {
    bool progressed = true;
    while (progressed) {
        progressed = false;
        lexer_skip_space(lex);
        lexer_skip_comment(lex);
        while (*lex->current == ';' || *lex->current == '\n') {
            lexer_advance(lex);
            progressed = true;
            lexer_skip_space(lex);
            lexer_skip_comment(lex);
        }
    }
}

/* Measure indentation at start of current line (spaces only, tabs = 4 spaces) */
static int measure_indent(me_dsl_lexer *lex) {
    const char *p = lex->current;
    int indent = 0;
    while (*p == ' ' || *p == '\t') {
        if (*p == ' ') {
            indent++;
        } else {
            indent += 4;  /* Tab = 4 spaces */
        }
        p++;
    }
    return indent;
}

/* Skip to next non-blank, non-comment line and measure its indentation */
static int peek_next_line_indent(me_dsl_lexer *lex) {
    me_dsl_lexer snapshot = *lex;

    /* Skip to end of current line */
    while (*lex->current && *lex->current != '\n') {
        lexer_advance(lex);
    }
    if (*lex->current == '\n') {
        lexer_advance(lex);
    }

    /* Skip blank lines and comment-only lines */
    while (*lex->current) {
        int indent = measure_indent(lex);
        /* Skip the whitespace */
        while (*lex->current == ' ' || *lex->current == '\t') {
            lexer_advance(lex);
        }
        /* Check if it's a blank line or comment-only line */
        if (*lex->current == '\n') {
            lexer_advance(lex);
            continue;
        }
        if (*lex->current == '#') {
            /* Skip comment line */
            while (*lex->current && *lex->current != '\n') {
                lexer_advance(lex);
            }
            if (*lex->current == '\n') {
                lexer_advance(lex);
            }
            continue;
        }
        /* Found a real line, restore and return its indent */
        *lex = snapshot;
        return indent;
    }

    /* End of file */
    *lex = snapshot;
    return 0;
}

static bool is_ident_start(char c) {
    return isalpha((unsigned char)c) || c == '_';
}

static bool is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static bool lexer_read_identifier(me_dsl_lexer *lex, const char **start_out, size_t *len_out) {
    if (!is_ident_start(*lex->current)) {
        return false;
    }
    const char *start = lex->current;
    while (is_ident_char(*lex->current)) {
        lexer_advance(lex);
    }
    if (start_out) {
        *start_out = start;
    }
    if (len_out) {
        *len_out = (size_t)(lex->current - start);
    }
    return true;
}

static bool lexer_match_keyword(me_dsl_lexer *lex, const char *keyword) {
    me_dsl_lexer snapshot = *lex;
    const char *start = NULL;
    size_t len = 0;
    if (!lexer_read_identifier(lex, &start, &len)) {
        return false;
    }
    if (strlen(keyword) == len && strncmp(start, keyword, len) == 0) {
        return true;
    }
    *lex = snapshot;
    return false;
}

static char *dsl_strndup(const char *start, size_t len) {
    char *out = malloc(len + 1);
    if (!out) {
        return NULL;
    }
    memcpy(out, start, len);
    out[len] = '\0';
    return out;
}

static char *dsl_copy_trimmed(const char *start, const char *end) {
    while (start < end && isspace((unsigned char)*start)) {
        start++;
    }
    while (end > start && isspace((unsigned char)end[-1])) {
        end--;
    }
    return dsl_strndup(start, (size_t)(end - start));
}

/* Comments inside continued expressions are whitespace. Preserve newlines and
 * quoted '#' characters while removing comment text from miniexpr input. */
static int dsl_digit_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

/* A separator is legal only between digits (except immediately after a base
 * prefix, handled by the caller). Copy digits without changing their values. */
static bool dsl_decimal_digits(const char **cursor, char **out, bool required) {
    const char *p = *cursor;
    bool digit = false;
    while (isdigit((unsigned char)*p) || *p == '_') {
        if (*p == '_') {
            if (!digit || !isdigit((unsigned char)p[1])) {
                return false;
            }
        } else {
            *(*out)++ = *p;
            digit = true;
        }
        p++;
    }
    *cursor = p;
    return !required || digit;
}

static bool dsl_number_literal(const char **cursor, char **out) {
    const char *p = *cursor;
    if (p[0] == '0' && p[1] && strchr("xXoObB", p[1])) {
        int base = (p[1] == 'x' || p[1] == 'X') ? 16 :
                   (p[1] == 'o' || p[1] == 'O') ? 8 : 2;
        p += 2;
        if (*p == '_') {
            p++;
        }
        uint64_t value = 0;
        bool digit = false;
        while (dsl_digit_value(*p) >= 0 || *p == '_') {
            if (*p == '_') {
                int next = dsl_digit_value(p[1]);
                if (!digit || next < 0 || next >= base) {
                    return false;
                }
            } else {
                int next = dsl_digit_value(*p);
                if (next >= base || value > (UINT64_MAX - next) / base) {
                    return false;
                }
                value = value * base + next;
                digit = true;
            }
            p++;
        }
        if (!digit) {
            return false;
        }
        *out += snprintf(*out, 32, "%" PRIu64, value);
    } else {
        char *integer_start = *out;
        if (!dsl_decimal_digits(&p, out, *p != '.')) {
            return false;
        }
        char *integer_end = *out;
        bool floating = false;
        if (*p == '.') {
            floating = true;
            *(*out)++ = *p++;
            if (!dsl_decimal_digits(&p, out, false)) {
                return false;
            }
        }
        if (*p == 'e' || *p == 'E') {
            floating = true;
            *(*out)++ = *p++;
            if (*p == '+' || *p == '-') {
                *(*out)++ = *p++;
            }
            if (!dsl_decimal_digits(&p, out, true)) {
                return false;
            }
        }
        if (!floating && integer_end - integer_start > 1 && *integer_start == '0') {
            for (char *q = integer_start; q < integer_end; q++) {
                if (*q != '0') {
                    return false;
                }
            }
        }
    }
    if (is_ident_char(*p) || *p == '.') {
        return false;
    }
    *cursor = p;
    return true;
}

static char *dsl_normalize_numbers(char *text, me_dsl_error *error, int line, int column) {
    size_t length = strlen(text);
    if (length > (SIZE_MAX - 32) / 2) {
        dsl_set_error(error, line, column, "expression is too large");
        free(text);
        return NULL;
    }
    char *result = malloc(length * 2 + 32);
    if (!result) {
        dsl_set_error(error, line, column, "out of memory");
        free(text);
        return NULL;
    }
    const char *p = text;
    char *out = result;
    while (*p) {
        const char *begin = p;
        if (*p == '\'' || *p == '"') {
            char quote = *p;
            *out++ = *p++;
            while (*p) {
                if (*p == '\\' && p[1]) {
                    *out++ = *p++;
                    *out++ = *p++;
                } else {
                    char c = *p++;
                    *out++ = c;
                    if (c == quote) {
                        break;
                    }
                }
            }
        } else if (is_ident_start(*p)) {
            do {
                *out++ = *p++;
            } while (is_ident_char(*p));
        } else if (isdigit((unsigned char)*p) || (*p == '.' && isdigit((unsigned char)p[1]))) {
            if (!dsl_number_literal(&p, &out)) {
                dsl_set_error(error, line, column, "invalid or out-of-range numeric literal");
                free(result);
                free(text);
                return NULL;
            }
        } else {
            *out++ = *p++;
        }
        for (const char *q = begin; q < p; q++) {
            if (*q == '\n') {
                line++;
                column = 1;
            } else {
                column++;
            }
        }
    }
    *out = '\0';
    free(text);
    return result;
}

static char *dsl_copy_expression(const char *start, const char *end,
                                 me_dsl_error *error, int line, int column) {
    while (start < end && isspace((unsigned char)*start)) {
        if (*start++ == '\n') {
            line++;
            column = 1;
        } else {
            column++;
        }
    }
    char *text = dsl_copy_trimmed(start, end);
    if (!text) {
        dsl_set_error(error, line, column, "out of memory");
        return NULL;
    }
    char quote = '\0';
    for (char *p = text; *p; p++) {
        if (quote) {
            if (*p == '\\' && p[1]) {
                p++;
            } else if (*p == quote) {
                quote = '\0';
            }
        } else if (*p == '\'' || *p == '"') {
            quote = *p;
        } else if (*p == '#') {
            while (*p && *p != '\n') {
                *p++ = ' ';
            }
            if (!*p) {
                break;
            }
        }
    }
    return dsl_normalize_numbers(text, error, line, column);
}

static char *dsl_build_compound_assign_expr(const char *lhs, size_t lhs_len,
                                            const char *op, const char *rhs,
                                            me_dsl_semantic_profile profile) {
    if (!lhs || lhs_len == 0 || !op || !rhs) {
        return NULL;
    }
    size_t rhs_len = strlen(rhs);
    if (strcmp(op, "//") == 0 && !dsl_menudet_typed_profile(profile)) {
        size_t total = 6 + lhs_len + 5 + rhs_len + 3 + 1;
        char *out = malloc(total);
        if (!out) {
            return NULL;
        }
        int wrote = snprintf(out, total, "floor(%.*s / (%s))", (int)lhs_len, lhs, rhs);
        if (wrote < 0 || (size_t)wrote >= total) {
            free(out);
            return NULL;
        }
        return out;
    }
    size_t op_len = strlen(op);
    size_t total = lhs_len + 1 + op_len + 3 + rhs_len + 2 + 1;
    char *out = malloc(total);
    if (!out) {
        return NULL;
    }
    int wrote = snprintf(out, total, "%.*s %s (%s)", (int)lhs_len, lhs, op, rhs);
    if (wrote < 0 || (size_t)wrote >= total) {
        free(out);
        return NULL;
    }
    return out;
}

static bool dsl_parse_fp_pragma_line(const char *start, const char *end,
                                     me_dsl_fp_mode *fp_mode_out,
                                     int line, me_dsl_error *error) {
    const char *p = start;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        p++;
    }
    if (p >= end || *p != '#') {
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    static const char prefix[] = "me:fp";
    size_t prefix_len = sizeof(prefix) - 1;
    if ((size_t)(end - p) < prefix_len || strncmp(p, prefix, prefix_len) != 0) {
        return false;
    }
    p += prefix_len;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p >= end || *p != '=') {
        dsl_set_error(error, line, (int)(p - start) + 1, "expected '=' after me:fp");
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    const char *value_start = p;
    while (p < end && is_ident_char(*p)) {
        p++;
    }
    const char *value_end = p;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p < end) {
        dsl_set_error(error, line, (int)(p - start) + 1, "unexpected trailing content in me:fp pragma");
        return false;
    }
    if (value_start == value_end) {
        dsl_set_error(error, line, (int)(value_start - start) + 1, "expected fp mode value after me:fp=");
        return false;
    }
    size_t value_len = (size_t)(value_end - value_start);
    if (value_len == 6 && strncmp(value_start, "strict", value_len) == 0) {
        *fp_mode_out = ME_DSL_FP_STRICT;
        return true;
    }
    if (value_len == 8 && strncmp(value_start, "contract", value_len) == 0) {
        *fp_mode_out = ME_DSL_FP_CONTRACT;
        return true;
    }
    if (value_len == 4 && strncmp(value_start, "fast", value_len) == 0) {
        *fp_mode_out = ME_DSL_FP_FAST;
        return true;
    }
    dsl_set_error(error, line, (int)(value_start - start) + 1,
                  "unknown me:fp value (expected 'strict', 'contract', or 'fast')");
    return false;
}

static bool dsl_parse_compiler_pragma_line(const char *start, const char *end,
                                           me_dsl_compiler *compiler_out,
                                           int line, me_dsl_error *error) {
    const char *p = start;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        p++;
    }
    if (p >= end || *p != '#') {
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    static const char prefix[] = "me:compiler";
    size_t prefix_len = sizeof(prefix) - 1;
    if ((size_t)(end - p) < prefix_len || strncmp(p, prefix, prefix_len) != 0) {
        return false;
    }
    p += prefix_len;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p >= end || *p != '=') {
        dsl_set_error(error, line, (int)(p - start) + 1, "expected '=' after me:compiler");
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    const char *value_start = p;
    while (p < end && is_ident_char(*p)) {
        p++;
    }
    const char *value_end = p;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p < end) {
        dsl_set_error(error, line, (int)(p - start) + 1, "unexpected trailing content in me:compiler pragma");
        return false;
    }
    if (value_start == value_end) {
        dsl_set_error(error, line, (int)(value_start - start) + 1, "expected compiler value after me:compiler=");
        return false;
    }
    size_t value_len = (size_t)(value_end - value_start);
    if (value_len == 3 && strncmp(value_start, "tcc", value_len) == 0) {
        *compiler_out = ME_DSL_COMPILER_LIBTCC;
        return true;
    }
    if (value_len == 2 && strncmp(value_start, "cc", value_len) == 0) {
        *compiler_out = ME_DSL_COMPILER_CC;
        return true;
    }
    dsl_set_error(error, line, (int)(value_start - start) + 1,
                  "unknown me:compiler value (expected 'tcc' or 'cc')");
    return false;
}

static bool dsl_parse_math_pragma_line(const char *start, const char *end,
                                       me_dsl_math_backend *math_out,
                                       int line, me_dsl_error *error) {
    const char *p = start;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        p++;
    }
    if (p >= end || *p != '#') {
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    static const char prefix[] = "me:math";
    size_t prefix_len = sizeof(prefix) - 1;
    if ((size_t)(end - p) < prefix_len || strncmp(p, prefix, prefix_len) != 0) {
        return false;
    }
    p += prefix_len;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p >= end || *p != '=') {
        dsl_set_error(error, line, (int)(p - start) + 1, "expected '=' after me:math");
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    const char *value_start = p;
    while (p < end && is_ident_char(*p)) {
        p++;
    }
    const char *value_end = p;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p < end) {
        dsl_set_error(error, line, (int)(p - start) + 1, "unexpected trailing content in me:math pragma");
        return false;
    }
    if (value_start == value_end) {
        dsl_set_error(error, line, (int)(value_start - start) + 1, "expected math backend value after me:math=");
        return false;
    }
    size_t value_len = (size_t)(value_end - value_start);
    if (value_len == 4 && strncmp(value_start, "auto", value_len) == 0) {
        *math_out = ME_DSL_MATH_AUTO;
        return true;
    }
    if (value_len == 6 && strncmp(value_start, "system", value_len) == 0) {
        *math_out = ME_DSL_MATH_SYSTEM;
        return true;
    }
    if (value_len == 5 && strncmp(value_start, "sleef", value_len) == 0) {
        *math_out = ME_DSL_MATH_SLEEF;
        return true;
    }
    if (value_len == 10 && strncmp(value_start, "accelerate", value_len) == 0) {
        *math_out = ME_DSL_MATH_ACCELERATE;
        return true;
    }
    dsl_set_error(error, line, (int)(value_start - start) + 1,
                  "unknown me:math value (expected 'auto', 'system', 'sleef', or 'accelerate')");
    return false;
}

static bool dsl_parse_ulp_pragma_line(const char *start, const char *end,
                                      me_dsl_sleef_ulp *ulp_out,
                                      int line, me_dsl_error *error) {
    const char *p = start;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) {
        p++;
    }
    if (p >= end || *p != '#') {
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    static const char prefix[] = "me:ulp";
    size_t prefix_len = sizeof(prefix) - 1;
    if ((size_t)(end - p) < prefix_len || strncmp(p, prefix, prefix_len) != 0) {
        return false;
    }
    p += prefix_len;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p >= end || *p != '=') {
        dsl_set_error(error, line, (int)(p - start) + 1, "expected '=' after me:ulp");
        return false;
    }
    p++;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    const char *value_start = p;
    while (p < end && is_ident_char(*p)) {
        p++;
    }
    const char *value_end = p;
    while (p < end && isspace((unsigned char)*p)) {
        p++;
    }
    if (p < end) {
        dsl_set_error(error, line, (int)(p - start) + 1, "unexpected trailing content in me:ulp pragma");
        return false;
    }
    if (value_start == value_end) {
        dsl_set_error(error, line, (int)(value_start - start) + 1, "expected SLEEF accuracy value after me:ulp=");
        return false;
    }
    size_t value_len = (size_t)(value_end - value_start);
    if (value_len == 3 && strncmp(value_start, "u10", value_len) == 0) {
        *ulp_out = ME_DSL_ULP_U10;
        return true;
    }
    if (value_len == 3 && strncmp(value_start, "u35", value_len) == 0) {
        *ulp_out = ME_DSL_ULP_U35;
        return true;
    }
    dsl_set_error(error, line, (int)(value_start - start) + 1,
                  "unknown me:ulp value (expected 'u10' or 'u35')");
    return false;
}

static bool dsl_parse_program_pragmas(const char *source,
                                      me_dsl_fp_mode *fp_mode_out,
                                      me_dsl_compiler *compiler_out,
                                      me_dsl_math_backend *math_out,
                                      me_dsl_sleef_ulp *ulp_out,
                                      bool *fp_explicit_out,
                                      bool *compiler_explicit_out,
                                      bool *math_explicit_out,
                                      bool *ulp_explicit_out,
                                      me_dsl_error *error) {
    if (!fp_mode_out || !compiler_out || !math_out || !ulp_out) {
        return false;
    }
    *fp_mode_out = ME_DSL_FP_STRICT;
    *compiler_out = ME_DSL_COMPILER_LIBTCC;
    *math_out = ME_DSL_MATH_AUTO;
    *ulp_out = ME_DSL_ULP_OMIT;
    if (fp_explicit_out) *fp_explicit_out = false;
    if (compiler_explicit_out) *compiler_explicit_out = false;
    if (math_explicit_out) *math_explicit_out = false;
    if (ulp_explicit_out) *ulp_explicit_out = false;
    if (!source) {
        return true;
    }

    const char *line_start = source;
    int line = 1;
    bool seen_fp_mode = false;
    bool seen_compiler = false;
    bool seen_math = false;
    bool seen_ulp = false;

    while (*line_start) {
        const char *line_end = line_start;
        while (*line_end && *line_end != '\n') {
            line_end++;
        }

        const char *p = line_start;
        while (p < line_end && (*p == ' ' || *p == '\t' || *p == '\r')) {
            p++;
        }
        if (p == line_end) {
            /* Keep scanning header section across blank lines. */
        }
        else if (*p == '#') {
            me_dsl_fp_mode parsed_fp_mode = *fp_mode_out;
            me_dsl_compiler parsed_compiler = *compiler_out;
            me_dsl_math_backend parsed_math = *math_out;
            me_dsl_sleef_ulp parsed_ulp = *ulp_out;
            const char *body = p + 1;
            while (body < line_end && isspace((unsigned char)*body)) {
                body++;
            }
            if ((size_t)(line_end - body) >= 5 && strncmp(body, "me:fp", 5) == 0) {
                if (seen_fp_mode) {
                    dsl_set_error(error, line, (int)(p - line_start) + 1,
                                  "duplicate me:fp pragma");
                    return false;
                }
                if (!dsl_parse_fp_pragma_line(line_start, line_end, &parsed_fp_mode, line, error)) {
                    return false;
                }
                *fp_mode_out = parsed_fp_mode;
                seen_fp_mode = true;
                if (fp_explicit_out) *fp_explicit_out = true;
            }
            else if ((size_t)(line_end - body) >= 11 && strncmp(body, "me:compiler", 11) == 0) {
                if (seen_compiler) {
                    dsl_set_error(error, line, (int)(p - line_start) + 1,
                                  "duplicate me:compiler pragma");
                    return false;
                }
                if (!dsl_parse_compiler_pragma_line(line_start, line_end, &parsed_compiler, line, error)) {
                    return false;
                }
                *compiler_out = parsed_compiler;
                seen_compiler = true;
                if (compiler_explicit_out) *compiler_explicit_out = true;
            }
            else if ((size_t)(line_end - body) >= 7 && strncmp(body, "me:math", 7) == 0) {
                if (seen_math) {
                    dsl_set_error(error, line, (int)(p - line_start) + 1,
                                  "duplicate me:math pragma");
                    return false;
                }
                if (!dsl_parse_math_pragma_line(line_start, line_end, &parsed_math, line, error)) {
                    return false;
                }
                *math_out = parsed_math;
                seen_math = true;
                if (math_explicit_out) *math_explicit_out = true;
            }
            else if ((size_t)(line_end - body) >= 6 && strncmp(body, "me:ulp", 6) == 0) {
                if (seen_ulp) {
                    dsl_set_error(error, line, (int)(p - line_start) + 1,
                                  "duplicate me:ulp pragma");
                    return false;
                }
                if (!dsl_parse_ulp_pragma_line(line_start, line_end, &parsed_ulp, line, error)) {
                    return false;
                }
                *ulp_out = parsed_ulp;
                seen_ulp = true;
                if (ulp_explicit_out) *ulp_explicit_out = true;
            }
            else if ((size_t)(line_end - body) >= 3 && strncmp(body, "me:", 3) == 0) {
                dsl_set_error(error, line, (int)(p - line_start) + 1,
                              "unknown me:* pragma (supported: me:fp, me:compiler, me:math, me:ulp)");
                return false;
            }
        }
        else {
            break;
        }

        if (*line_end == '\0') {
            break;
        }
        line_start = line_end + 1;
        line++;
    }

    return true;
}

me_dsl_expr *dsl_expr_new(char *text, int line, int column) {
    me_dsl_expr *expr = malloc(sizeof(*expr));
    if (!expr) {
        free(text);
        return NULL;
    }
    expr->text = text;
    expr->line = line;
    expr->column = column;
    return expr;
}

static void dsl_expr_free(me_dsl_expr *expr) {
    if (!expr) {
        return;
    }
    free(expr->text);
    free(expr);
}

void dsl_stmt_free(me_dsl_stmt *stmt);

void dsl_block_free(me_dsl_block *block) {
    if (!block) {
        return;
    }
    for (int i = 0; i < block->nstmts; i++) {
        dsl_stmt_free(block->stmts[i]);
    }
    free(block->stmts);
    block->stmts = NULL;
    block->nstmts = 0;
    block->capacity = 0;
}

bool dsl_block_push(me_dsl_block *block, me_dsl_stmt *stmt, me_dsl_error *error) {
    if (!block || !stmt) {
        return false;
    }
    if (block->nstmts == block->capacity) {
        int new_cap = block->capacity ? block->capacity * 2 : 8;
        me_dsl_stmt **next = realloc(block->stmts, (size_t)new_cap * sizeof(*next));
        if (!next) {
            dsl_set_error(error, stmt->line, stmt->column, "out of memory");
            return false;
        }
        block->stmts = next;
        block->capacity = new_cap;
    }
    block->stmts[block->nstmts++] = stmt;
    return true;
}

me_dsl_stmt *dsl_stmt_new(me_dsl_stmt_kind kind, int line, int column) {
    me_dsl_stmt *stmt = calloc(1, sizeof(*stmt));
    if (!stmt) {
        return NULL;
    }
    stmt->kind = kind;
    stmt->line = line;
    stmt->column = column;
    return stmt;
}

void dsl_stmt_free(me_dsl_stmt *stmt) {
    if (!stmt) {
        return;
    }
    switch (stmt->kind) {
    case ME_DSL_STMT_ASSIGN:
        free(stmt->as.assign.name);
        dsl_expr_free(stmt->as.assign.value);
        break;
    case ME_DSL_STMT_EXPR:
        dsl_expr_free(stmt->as.expr_stmt.expr);
        break;
    case ME_DSL_STMT_RETURN:
        dsl_expr_free(stmt->as.return_stmt.expr);
        break;
    case ME_DSL_STMT_PRINT:
        dsl_expr_free(stmt->as.print_stmt.call);
        break;
    case ME_DSL_STMT_IF:
        dsl_expr_free(stmt->as.if_stmt.cond);
        dsl_block_free(&stmt->as.if_stmt.then_block);
        for (int i = 0; i < stmt->as.if_stmt.n_elifs; i++) {
            dsl_expr_free(stmt->as.if_stmt.elif_branches[i].cond);
            dsl_block_free(&stmt->as.if_stmt.elif_branches[i].block);
        }
        free(stmt->as.if_stmt.elif_branches);
        if (stmt->as.if_stmt.has_else) {
            dsl_block_free(&stmt->as.if_stmt.else_block);
        }
        break;
    case ME_DSL_STMT_WHILE:
        dsl_expr_free(stmt->as.while_loop.cond);
        dsl_block_free(&stmt->as.while_loop.body);
        break;
    case ME_DSL_STMT_FOR:
        free(stmt->as.for_loop.var);
        dsl_expr_free(stmt->as.for_loop.limit);
        dsl_block_free(&stmt->as.for_loop.body);
        break;
    case ME_DSL_STMT_BREAK:
    case ME_DSL_STMT_CONTINUE:
        dsl_expr_free(stmt->as.flow.cond);
        break;
    }
    free(stmt);
}

static bool consume_char(me_dsl_lexer *lex, char c) {
    lexer_skip_space(lex);
    if (*lex->current != c) {
        return false;
    }
    lexer_advance(lex);
    return true;
}

static char *parse_expression_until_stmt_end(me_dsl_lexer *lex, me_dsl_error *error, int line, int column) {
    lexer_skip_space(lex);
    const char *start = lex->current;
    int expression_line = lex->line, expression_column = lex->column;
    int depth = 0;

    while (*lex->current) {
        char c = *lex->current;
        if (c == '"' || c == '\'') {
            char quote = c;
            lexer_advance(lex);
            while (*lex->current) {
                if (*lex->current == '\\') {
                    lexer_advance(lex);
                    if (!*lex->current || *lex->current == '\n') {
                        dsl_set_error(error, line, column, "unterminated string literal");
                        return NULL;
                    }
                    lexer_advance(lex);
                    continue;
                }
                if (*lex->current == quote) {
                    lexer_advance(lex);
                    break;
                }
                if (*lex->current == '\n') {
                    dsl_set_error(error, line, column, "unterminated string literal");
                    return NULL;
                }
                lexer_advance(lex);
            }
            if (!*lex->current && *(lex->current - 1) != quote) {
                dsl_set_error(error, line, column, "unterminated string literal");
                return NULL;
            }
            continue;
        }
        if (c == '#' && depth > 0) {
            lexer_skip_comment(lex);
            continue;
        }
        if (c == '(') {
            depth++;
        }
        else if (c == ')') {
            if (depth == 0) {
                dsl_set_error(error, lex->line, lex->column, "unexpected ')'");
                return NULL;
            }
            depth--;
        }
        /* Stop at statement end: semicolon, newline, or comment */
        if (depth == 0 && (c == ';' || c == '\n' || c == '#')) {
            break;
        }
        lexer_advance(lex);
    }

    if (depth != 0) {
        dsl_set_error(error, line, column, "unclosed '(' in expression");
        return NULL;
    }

    char *text = dsl_copy_expression(start, lex->current, error, expression_line, expression_column);
    if (!text) {
        return NULL;
    }
    if (!text || text[0] == '\0') {
        free(text);
        dsl_set_error(error, line, column, "expected expression");
        return NULL;
    }
    return text;
}

static char *parse_expression_in_parens(me_dsl_lexer *lex, me_dsl_error *error, int line, int column) {
    lexer_skip_space(lex);
    if (*lex->current != '(') {
        dsl_set_error(error, line, column, "expected '('");
        return NULL;
    }
    lexer_advance(lex);
    const char *start = lex->current;
    int expression_line = lex->line, expression_column = lex->column;
    int depth = 1;

    while (*lex->current) {
        char c = *lex->current;
        if (c == '"' || c == '\'') {
            char quote = c;
            lexer_advance(lex);
            while (*lex->current) {
                if (*lex->current == '\\') {
                    lexer_advance(lex);
                    if (!*lex->current || *lex->current == '\n') {
                        dsl_set_error(error, line, column, "unterminated string literal");
                        return NULL;
                    }
                    lexer_advance(lex);
                    continue;
                }
                if (*lex->current == quote) {
                    lexer_advance(lex);
                    break;
                }
                if (*lex->current == '\n') {
                    dsl_set_error(error, line, column, "unterminated string literal");
                    return NULL;
                }
                lexer_advance(lex);
            }
            if (!*lex->current && *(lex->current - 1) != quote) {
                dsl_set_error(error, line, column, "unterminated string literal");
                return NULL;
            }
            continue;
        }
        if (c == '#') {
            lexer_skip_comment(lex);
            continue;
        }
        if (c == '(') {
            depth++;
        }
        else if (c == ')') {
            depth--;
            if (depth == 0) {
                break;
            }
        }
        lexer_advance(lex);
    }

    if (*lex->current != ')') {
        dsl_set_error(error, line, column, "unclosed '(' in range");
        return NULL;
    }

    const char *end = lex->current;
    lexer_advance(lex);

    char *text = dsl_copy_expression(start, end, error, expression_line, expression_column);
    if (!text) {
        return NULL;
    }
    if (!text || text[0] == '\0') {
        free(text);
        dsl_set_error(error, line, column, "expected expression in range()");
        return NULL;
    }
    return text;
}

static bool parse_indented_block(me_dsl_lexer *lex, me_dsl_block *block, int min_indent,
                                 bool in_loop, me_dsl_error *error);
static int measure_line_indent_from_start(const char *line_start);
static void skip_line_whitespace(me_dsl_lexer *lex);

static bool parse_break_or_continue(me_dsl_lexer *lex, me_dsl_block *block,
                                    me_dsl_stmt_kind kind, int line, int column,
                                    bool in_loop, me_dsl_error *error) {
    me_dsl_stmt *stmt = dsl_stmt_new(kind, line, column);
    if (!stmt) {
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }

    if (!in_loop) {
        dsl_set_error(error, line, column, "break/continue only allowed inside loops");
        dsl_stmt_free(stmt);
        return false;
    }

    lexer_skip_space(lex);
    if (lexer_match_keyword(lex, "if")) {
        dsl_set_error(error, line, column,
                      "deprecated 'break if'/'continue if' syntax; use 'if <cond>:' with break/continue");
        dsl_stmt_free(stmt);
        return false;
    }

    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }
    return true;
}

static bool parse_if_condition(me_dsl_lexer *lex, int line, int column,
                               const char *keyword, me_dsl_expr **out_expr,
                               me_dsl_error *error) {
    char *cond_text = parse_expression_until_stmt_end(lex, error, line, column);
    if (!cond_text) {
        return false;
    }

    size_t len = strlen(cond_text);
    while (len > 0 && isspace((unsigned char)cond_text[len - 1])) {
        len--;
    }
    if (len == 0 || cond_text[len - 1] != ':') {
        dsl_set_error(error, line, column, "expected ':' after condition");
        free(cond_text);
        return false;
    }
    cond_text[len - 1] = '\0';
    len = strlen(cond_text);
    while (len > 0 && isspace((unsigned char)cond_text[len - 1])) {
        cond_text[len - 1] = '\0';
        len--;
    }
    if (len == 0) {
        char msg[64];
        snprintf(msg, sizeof(msg), "expected condition after '%s'", keyword);
        dsl_set_error(error, line, column, msg);
        free(cond_text);
        return false;
    }

    *out_expr = dsl_expr_new(cond_text, line, column);
    if (!*out_expr) {
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    return true;
}

static bool parse_else_header(me_dsl_lexer *lex, int line, int column, me_dsl_error *error) {
    char *tail = parse_expression_until_stmt_end(lex, error, line, column);
    if (!tail) {
        return false;
    }
    char *p = tail;
    while (*p && isspace((unsigned char)*p)) {
        p++;
    }
    size_t len = strlen(p);
    while (len > 0 && isspace((unsigned char)p[len - 1])) {
        len--;
    }
    if (len != 1 || p[0] != ':') {
        dsl_set_error(error, line, column, "expected ':' after else");
        free(tail);
        return false;
    }
    free(tail);
    return true;
}

static bool parse_if_body(me_dsl_lexer *lex, me_dsl_block *out_block, int line, int column,
                          bool in_loop, me_dsl_error *error) {
    int body_indent = peek_next_line_indent(lex);
    int current_indent = lex->indent_stack[lex->indent_depth];
    if (body_indent <= current_indent) {
        dsl_set_error(error, lex->line, lex->column, "expected indented block after ':'");
        return false;
    }

    if (lex->indent_depth >= 31) {
        dsl_set_error(error, line, column, "too many nested blocks");
        return false;
    }

    lex->indent_depth++;
    lex->indent_stack[lex->indent_depth] = body_indent;

    if (!parse_indented_block(lex, out_block, body_indent, in_loop, error)) {
        lex->indent_depth--;
        dsl_block_free(out_block);
        return false;
    }

    lex->indent_depth--;
    return true;
}

static bool dsl_if_add_elif(me_dsl_stmt *stmt, me_dsl_expr *cond, me_dsl_block *block, me_dsl_error *error) {
    if (stmt->as.if_stmt.n_elifs == stmt->as.if_stmt.elif_capacity) {
        int new_cap = stmt->as.if_stmt.elif_capacity ? stmt->as.if_stmt.elif_capacity * 2 : 2;
        me_dsl_if_branch *next = realloc(stmt->as.if_stmt.elif_branches, (size_t)new_cap * sizeof(*next));
        if (!next) {
            dsl_set_error(error, stmt->line, stmt->column, "out of memory");
            return false;
        }
        stmt->as.if_stmt.elif_branches = next;
        stmt->as.if_stmt.elif_capacity = new_cap;
    }
    stmt->as.if_stmt.elif_branches[stmt->as.if_stmt.n_elifs].cond = cond;
    stmt->as.if_stmt.elif_branches[stmt->as.if_stmt.n_elifs].block = *block;
    stmt->as.if_stmt.n_elifs++;
    return true;
}

static bool parse_if(me_dsl_lexer *lex, me_dsl_block *block, int line, int column,
                     bool in_loop, me_dsl_error *error) {
    me_dsl_expr *cond = NULL;
    if (!parse_if_condition(lex, line, column, "if", &cond, error)) {
        return false;
    }

    me_dsl_block then_block;
    if (!parse_if_body(lex, &then_block, line, column, in_loop, error)) {
        dsl_expr_free(cond);
        return false;
    }

    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_IF, line, column);
    if (!stmt) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_expr_free(cond);
        dsl_block_free(&then_block);
        return false;
    }
    stmt->as.if_stmt.cond = cond;
    stmt->as.if_stmt.then_block = then_block;
    stmt->as.if_stmt.elif_branches = NULL;
    stmt->as.if_stmt.n_elifs = 0;
    stmt->as.if_stmt.elif_capacity = 0;
    stmt->as.if_stmt.has_else = 0;

    int stmt_indent = lex->indent_stack[lex->indent_depth];
    for (;;) {
        me_dsl_lexer line_snapshot = *lex;
        const char *line_start = lex->current;
        if (*line_start == '\0') {
            break;
        }
        int line_indent = measure_line_indent_from_start(line_start);
        skip_line_whitespace(lex);
        if (*lex->current == '\n') {
            lexer_advance(lex);
            continue;
        }
        if (*lex->current == '#') {
            while (*lex->current && *lex->current != '\n') {
                lexer_advance(lex);
            }
            if (*lex->current == '\n') {
                lexer_advance(lex);
            }
            continue;
        }
        if (line_indent != stmt_indent) {
            *lex = line_snapshot;
            break;
        }
        if (!is_ident_start(*lex->current)) {
            *lex = line_snapshot;
            break;
        }
        me_dsl_lexer ident_snapshot = *lex;
        const char *ident_start = NULL;
        size_t ident_len = 0;
        lexer_read_identifier(lex, &ident_start, &ident_len);

        if (ident_len == 4 && strncmp(ident_start, "elif", ident_len) == 0) {
            if (stmt->as.if_stmt.has_else) {
                dsl_set_error(error, ident_snapshot.line, ident_snapshot.column,
                              "elif not allowed after else");
                dsl_stmt_free(stmt);
                return false;
            }
            me_dsl_expr *elif_cond = NULL;
            if (!parse_if_condition(lex, ident_snapshot.line, ident_snapshot.column,
                                    "elif", &elif_cond, error)) {
                dsl_stmt_free(stmt);
                return false;
            }
            me_dsl_block elif_block;
            if (!parse_if_body(lex, &elif_block, ident_snapshot.line, ident_snapshot.column,
                               in_loop, error)) {
                dsl_expr_free(elif_cond);
                dsl_stmt_free(stmt);
                return false;
            }
            if (!dsl_if_add_elif(stmt, elif_cond, &elif_block, error)) {
                dsl_expr_free(elif_cond);
                dsl_block_free(&elif_block);
                dsl_stmt_free(stmt);
                return false;
            }
            continue;
        }
        if (ident_len == 4 && strncmp(ident_start, "else", ident_len) == 0) {
            if (stmt->as.if_stmt.has_else) {
                dsl_set_error(error, ident_snapshot.line, ident_snapshot.column,
                              "else already defined");
                dsl_stmt_free(stmt);
                return false;
            }
            if (!parse_else_header(lex, ident_snapshot.line, ident_snapshot.column, error)) {
                dsl_stmt_free(stmt);
                return false;
            }
            if (!parse_if_body(lex, &stmt->as.if_stmt.else_block, ident_snapshot.line,
                               ident_snapshot.column, in_loop, error)) {
                dsl_stmt_free(stmt);
                return false;
            }
            stmt->as.if_stmt.has_else = 1;
            break;
        }

        *lex = line_snapshot;
        break;
    }

    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }

    return true;
}

static bool parse_while(me_dsl_lexer *lex, me_dsl_block *block, int line, int column,
                        me_dsl_error *error) {
    me_dsl_expr *cond = NULL;
    if (!parse_if_condition(lex, line, column, "while", &cond, error)) {
        return false;
    }

    me_dsl_block while_block;
    if (!parse_if_body(lex, &while_block, line, column, true, error)) {
        dsl_expr_free(cond);
        return false;
    }

    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_WHILE, line, column);
    if (!stmt) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_expr_free(cond);
        dsl_block_free(&while_block);
        return false;
    }
    stmt->as.while_loop.cond = cond;
    stmt->as.while_loop.body = while_block;

    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }

    return true;
}

static bool parse_for(me_dsl_lexer *lex, me_dsl_block *block, int line, int column, me_dsl_error *error) {
    lexer_skip_space(lex);
    const char *var_start = NULL;
    size_t var_len = 0;
    if (!lexer_read_identifier(lex, &var_start, &var_len)) {
        dsl_set_error(error, line, column, "expected loop variable");
        return false;
    }
    char *var = dsl_strndup(var_start, var_len);
    if (!var) {
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }

    lexer_skip_space(lex);
    if (!lexer_match_keyword(lex, "in")) {
        free(var);
        dsl_set_error(error, line, column, "expected 'in' after loop variable");
        return false;
    }

    lexer_skip_space(lex);
    if (!lexer_match_keyword(lex, "range")) {
        free(var);
        dsl_set_error(error, line, column, "expected 'range' in loop");
        return false;
    }

    char *limit_text = parse_expression_in_parens(lex, error, line, column);
    if (!limit_text) {
        free(var);
        return false;
    }

    /* Expect colon for Python-style syntax */
    lexer_skip_space(lex);
    if (!consume_char(lex, ':')) {
        free(var);
        free(limit_text);
        dsl_set_error(error, line, column, "expected ':' after range()");
        return false;
    }

    /* Check for body indentation */
    int body_indent = peek_next_line_indent(lex);
    int current_indent = lex->indent_stack[lex->indent_depth];

    if (body_indent <= current_indent) {
        free(var);
        free(limit_text);
        dsl_set_error(error, lex->line, lex->column, "expected indented block after ':'");
        return false;
    }

    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_FOR, line, column);
    if (!stmt) {
        free(var);
        free(limit_text);
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    stmt->as.for_loop.var = var;
    stmt->as.for_loop.limit = dsl_expr_new(limit_text, line, column);
    if (!stmt->as.for_loop.limit) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_stmt_free(stmt);
        return false;
    }

    /* Push new indentation level */
    if (lex->indent_depth >= 31) {
        dsl_set_error(error, line, column, "too many nested blocks");
        dsl_stmt_free(stmt);
        return false;
    }
    lex->indent_depth++;
    lex->indent_stack[lex->indent_depth] = body_indent;

    /* Parse the indented block */
    if (!parse_indented_block(lex, &stmt->as.for_loop.body, body_indent, true, error)) {
        lex->indent_depth--;
        dsl_stmt_free(stmt);
        return false;
    }

    /* Pop indentation level */
    lex->indent_depth--;

    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }
    return true;
}

static bool parse_assignment_or_expr(me_dsl_lexer *lex, me_dsl_block *block, me_dsl_error *error) {
    me_dsl_lexer snapshot = *lex;
    const char *ident_start = NULL;
    size_t ident_len = 0;
    if (!lexer_read_identifier(lex, &ident_start, &ident_len)) {
        return false;
    }

    int line = snapshot.line;
    int column = snapshot.column;

    lexer_skip_space(lex);
    if (*lex->current == '=') {
        lexer_advance(lex);
        char *expr_text = parse_expression_until_stmt_end(lex, error, line, column);
        if (!expr_text) {
            return false;
        }
        me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_ASSIGN, line, column);
        if (!stmt) {
            free(expr_text);
            dsl_set_error(error, line, column, "out of memory");
            return false;
        }
        stmt->as.assign.name = dsl_strndup(ident_start, ident_len);
        stmt->as.assign.value = dsl_expr_new(expr_text, line, column);
        if (!stmt->as.assign.name || !stmt->as.assign.value) {
            dsl_set_error(error, line, column, "out of memory");
            dsl_stmt_free(stmt);
            return false;
        }
        if (!dsl_block_push(block, stmt, error)) {
            dsl_stmt_free(stmt);
            return false;
        }
        return true;
    }

    const char *compound_op = NULL;
    int advance_count = 0;
    if (lex->current[0] == '+' && lex->current[1] == '=') {
        compound_op = "+";
        advance_count = 2;
    } else if (lex->current[0] == '-' && lex->current[1] == '=') {
        compound_op = "-";
        advance_count = 2;
    } else if (lex->current[0] == '*' && lex->current[1] == '=') {
        compound_op = "*";
        advance_count = 2;
    } else if (lex->current[0] == '/' && lex->current[1] == '=') {
        compound_op = "/";
        advance_count = 2;
    } else if (lex->current[0] == '/' && lex->current[1] == '/' && lex->current[2] == '=') {
        compound_op = "//";
        advance_count = 3;
    }
    if (compound_op) {
        for (int i = 0; i < advance_count; i++) {
            lexer_advance(lex);
        }
        char *rhs_text = parse_expression_until_stmt_end(lex, error, line, column);
        if (!rhs_text) {
            return false;
        }
        char *expr_text = dsl_build_compound_assign_expr(ident_start, ident_len, compound_op, rhs_text,
                                                         lex->semantic_profile);
        free(rhs_text);
        if (!expr_text) {
            dsl_set_error(error, line, column, "out of memory");
            return false;
        }
        me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_ASSIGN, line, column);
        if (!stmt) {
            free(expr_text);
            dsl_set_error(error, line, column, "out of memory");
            return false;
        }
        stmt->as.assign.name = dsl_strndup(ident_start, ident_len);
        stmt->as.assign.value = dsl_expr_new(expr_text, line, column);
        if (!stmt->as.assign.name || !stmt->as.assign.value) {
            dsl_set_error(error, line, column, "out of memory");
            dsl_stmt_free(stmt);
            return false;
        }
        if (!dsl_block_push(block, stmt, error)) {
            dsl_stmt_free(stmt);
            return false;
        }
        return true;
    }

    *lex = snapshot;
    return false;
}

static bool parse_expression_stmt(me_dsl_lexer *lex, me_dsl_block *block, me_dsl_error *error) {
    int line = lex->line;
    int column = lex->column;
    char *expr_text = parse_expression_until_stmt_end(lex, error, line, column);
    if (!expr_text) {
        return false;
    }
    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_EXPR, line, column);
    if (!stmt) {
        free(expr_text);
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    stmt->as.expr_stmt.expr = dsl_expr_new(expr_text, line, column);
    if (!stmt->as.expr_stmt.expr) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_stmt_free(stmt);
        return false;
    }
    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }
    return true;
}

static bool parse_return_stmt(me_dsl_lexer *lex, me_dsl_block *block,
                              int line, int column, me_dsl_error *error) {
    char *expr_text = parse_expression_until_stmt_end(lex, error, line, column);
    if (!expr_text) {
        return false;
    }
    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_RETURN, line, column);
    if (!stmt) {
        free(expr_text);
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    stmt->as.return_stmt.expr = dsl_expr_new(expr_text, line, column);
    if (!stmt->as.return_stmt.expr) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_stmt_free(stmt);
        return false;
    }
    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }
    return true;
}

static bool parse_print_stmt(me_dsl_lexer *lex, me_dsl_block *block, int line, int column, me_dsl_error *error) {
    char *expr_text = parse_expression_until_stmt_end(lex, error, line, column);
    if (!expr_text) {
        return false;
    }
    me_dsl_stmt *stmt = dsl_stmt_new(ME_DSL_STMT_PRINT, line, column);
    if (!stmt) {
        free(expr_text);
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    stmt->as.print_stmt.call = dsl_expr_new(expr_text, line, column);
    if (!stmt->as.print_stmt.call) {
        dsl_set_error(error, line, column, "out of memory");
        dsl_stmt_free(stmt);
        return false;
    }
    if (!dsl_block_push(block, stmt, error)) {
        dsl_stmt_free(stmt);
        return false;
    }
    return true;
}

/* Docstrings are documentation, not runtime string expressions. Keep advancing
 * the original lexer so diagnostics after multiline strings retain locations. */
static bool parse_docstring(me_dsl_lexer *lex, me_dsl_error *error) {
    int line = lex->line, column = lex->column;
    char quote = *lex->current;
    bool triple = lex->current[1] == quote && lex->current[2] == quote;
    int width = triple ? 3 : 1;
    for (int i = 0; i < width; i++) {
        lexer_advance(lex);
    }
    while (*lex->current) {
        if (*lex->current == quote &&
            (!triple || (lex->current[1] == quote && lex->current[2] == quote))) {
            for (int i = 0; i < width; i++) {
                lexer_advance(lex);
            }
            return true;
        }
        if (*lex->current == '\\') {
            lexer_advance(lex);
            if (*lex->current) {
                lexer_advance(lex);
            }
        } else {
            if (!triple && *lex->current == '\n') {
                break;
            }
            lexer_advance(lex);
        }
    }
    dsl_set_error(error, line, column, "unterminated docstring");
    return false;
}

static bool parse_statement(me_dsl_lexer *lex, me_dsl_block *block, bool in_loop,
                             bool simple_only, me_dsl_error *error) {
    lexer_skip_space(lex);
    bool allow_docstring = lex->allow_docstring;
    lex->allow_docstring = false;
    if (allow_docstring && *lex->current && strchr("rRuU", *lex->current) &&
        (lex->current[1] == '\'' || lex->current[1] == '"')) {
        lexer_advance(lex);
    }
    if (allow_docstring && (*lex->current == '\'' || *lex->current == '"')) {
        return parse_docstring(lex, error);
    }
    if (*lex->current == '\0') {
        return false;
    }

    if (is_ident_start(*lex->current)) {
        me_dsl_lexer snapshot = *lex;
        const char *ident_start = NULL;
        size_t ident_len = 0;
        lexer_read_identifier(lex, &ident_start, &ident_len);

        if (ident_len == 4 && strncmp(ident_start, "pass", ident_len) == 0) {
            /* No runtime node is needed, including for otherwise empty suites. */
            return true;
        }

        if (simple_only &&
            ((ident_len == 3 && strncmp(ident_start, "for", ident_len) == 0) ||
             (ident_len == 5 && strncmp(ident_start, "while", ident_len) == 0) ||
             (ident_len == 2 && strncmp(ident_start, "if", ident_len) == 0))) {
            dsl_set_error(error, snapshot.line, snapshot.column,
                          "compound statements cannot follow ';'");
            return false;
        }

        if (ident_len == 3 && strncmp(ident_start, "for", ident_len) == 0) {
            return parse_for(lex, block, snapshot.line, snapshot.column, error);
        }
        if (ident_len == 5 && strncmp(ident_start, "while", ident_len) == 0) {
            return parse_while(lex, block, snapshot.line, snapshot.column, error);
        }
        if (ident_len == 2 && strncmp(ident_start, "if", ident_len) == 0) {
            return parse_if(lex, block, snapshot.line, snapshot.column, in_loop, error);
        }
        if (ident_len == 6 && strncmp(ident_start, "return", ident_len) == 0) {
            return parse_return_stmt(lex, block, snapshot.line, snapshot.column, error);
        }
        if (ident_len == 3 && strncmp(ident_start, "def", ident_len) == 0) {
            dsl_set_error(error, snapshot.line, snapshot.column, "unexpected 'def' inside function");
            return false;
        }
        if (ident_len == 4 && strncmp(ident_start, "elif", ident_len) == 0) {
            dsl_set_error(error, snapshot.line, snapshot.column, "unexpected 'elif' without matching 'if'");
            return false;
        }
        if (ident_len == 4 && strncmp(ident_start, "else", ident_len) == 0) {
            dsl_set_error(error, snapshot.line, snapshot.column, "unexpected 'else' without matching 'if'");
            return false;
        }
        if (ident_len == 5 && strncmp(ident_start, "print", ident_len) == 0) {
            *lex = snapshot;
            return parse_print_stmt(lex, block, snapshot.line, snapshot.column, error);
        }
        if (ident_len == 5 && strncmp(ident_start, "break", ident_len) == 0) {
            return parse_break_or_continue(lex, block, ME_DSL_STMT_BREAK,
                                           snapshot.line, snapshot.column, in_loop, error);
        }
        if (ident_len == 8 && strncmp(ident_start, "continue", ident_len) == 0) {
            return parse_break_or_continue(lex, block, ME_DSL_STMT_CONTINUE,
                                           snapshot.line, snapshot.column, in_loop, error);
        }

        *lex = snapshot;
        if (parse_assignment_or_expr(lex, block, error)) {
            return true;
        }
        /* A recognized assignment that failed is not an expression statement.
         * Preserve its error instead of parsing (or discarding) its tail. */
        if (lex->current != snapshot.current) {
            return false;
        }
    }

    return parse_expression_stmt(lex, block, error);
}

/* Skip to the start of the next line and consume leading whitespace up to expected indent */
static void skip_to_line_start(me_dsl_lexer *lex) {
    /* Skip rest of current line */
    while (*lex->current && *lex->current != '\n') {
        lexer_advance(lex);
    }
    if (*lex->current == '\n') {
        lexer_advance(lex);
    }
}

/* Get line indentation from current position (must be at start of line content or whitespace) */
static int measure_line_indent_from_start(const char *line_start) {
    const char *p = line_start;
    int indent = 0;
    while (*p == ' ' || *p == '\t') {
        if (*p == ' ') {
            indent++;
        } else {
            indent += 4;
        }
        p++;
    }
    return indent;
}

/* Skip whitespace at current position (spaces/tabs only) */
static void skip_line_whitespace(me_dsl_lexer *lex) {
    while (*lex->current == ' ' || *lex->current == '\t') {
        lexer_advance(lex);
    }
}

/* Parse an indented block (Python-style) */
static bool parse_indented_block(me_dsl_lexer *lex, me_dsl_block *block, int min_indent,
                                 bool in_loop, me_dsl_error *error) {
    memset(block, 0, sizeof(*block));

    /* Skip to the first line of the block */
    lexer_skip_space(lex);
    lexer_skip_comment(lex);
    if (*lex->current && *lex->current != '\n') {
        dsl_set_error(error, lex->line, lex->column,
                      "expected newline before indented block");
        return false;
    }
    skip_to_line_start(lex);

    while (*lex->current) {
        /* Remember position at start of line */
        me_dsl_lexer line_snapshot = *lex;
        const char *line_start = lex->current;

        /* Get this line's indentation */
        int line_indent = measure_line_indent_from_start(line_start);

        /* Skip the leading whitespace */
        skip_line_whitespace(lex);

        /* Blank line? */
        if (*lex->current == '\n') {
            lexer_advance(lex);
            continue;
        }

        /* Comment-only line? */
        if (*lex->current == '#') {
            while (*lex->current && *lex->current != '\n') {
                lexer_advance(lex);
            }
            if (*lex->current == '\n') {
                lexer_advance(lex);
            }
            continue;
        }

        /* End of file? */
        if (*lex->current == '\0') {
            return true;
        }

        /* Check if indentation is enough for this block */
        if (line_indent < min_indent) {
            /* Dedent - block is done. Restore to start of this line. */
            *lex = line_snapshot;
            return true;
        }

        /* Indentation is sufficient, parse the statement */
        if (!parse_statement(lex, block, in_loop, false, error)) {
            return false;
        }

        /* After statement, move to next line if we haven't already.
         * But if we're already at a line start (column 1), the statement
         * parser (e.g., for-loop) already positioned us correctly. */
        if (lex->column != 1) {
            /* Parse each simple statement without remeasuring indentation or
             * crossing a newline. Semicolons in strings stay in expressions. */
            skip_line_whitespace(lex);
            while (*lex->current == ';') {
                lexer_advance(lex);
                skip_line_whitespace(lex);
                if (!*lex->current || *lex->current == '\n' || *lex->current == '#') {
                    break;
                }
                if (*lex->current == ';') {
                    dsl_set_error(error, lex->line, lex->column, "expected statement after ';'");
                    return false;
                }
                if (!parse_statement(lex, block, in_loop, true, error)) {
                    return false;
                }
                skip_line_whitespace(lex);
            }
            if (*lex->current && *lex->current != '\n' && *lex->current != '#') {
                dsl_set_error(error, lex->line, lex->column,
                              "expected ';' or newline after statement");
                return false;
            }
            while (*lex->current && *lex->current != '\n') {
                lexer_advance(lex);
            }
            if (*lex->current == '\n') {
                lexer_advance(lex);
            }
        }
    }

    return true;
}

static bool dsl_program_add_param(me_dsl_program *program, const char *start, size_t len,
                                  int line, int column, me_dsl_error *error) {
    if (!program || !start || len == 0) {
        dsl_set_error(error, line, column, "expected parameter name");
        return false;
    }
    if (program->nparams >= ME_MAX_VARS) {
        dsl_set_error(error, line, column, "too many kernel parameters");
        return false;
    }
    if (program->nparams == program->param_capacity) {
        int new_cap = program->param_capacity ? program->param_capacity * 2 : 4;
        char **next = realloc(program->params, (size_t)new_cap * sizeof(*next));
        if (!next) {
            dsl_set_error(error, line, column, "out of memory");
            return false;
        }
        program->params = next;
        program->param_capacity = new_cap;
    }
    for (int i = 0; i < program->nparams; i++) {
        if (strlen(program->params[i]) == len &&
            strncmp(program->params[i], start, len) == 0) {
            dsl_set_error(error, line, column, "duplicate parameter name");
            return false;
        }
    }
    char *name = dsl_strndup(start, len);
    if (!name) {
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }
    program->params[program->nparams++] = name;
    return true;
}

static bool parse_dtype_annotation(me_dsl_lexer *lex, me_dtype *dtype, me_dsl_error *error) {
    static const struct { const char *name; me_dtype dtype; } types[] = {
        {"bool", ME_BOOL}, {"int8", ME_INT8}, {"int16", ME_INT16},
        {"int32", ME_INT32}, {"int64", ME_INT64}, {"uint8", ME_UINT8},
        {"uint16", ME_UINT16}, {"uint32", ME_UINT32}, {"uint64", ME_UINT64},
        {"float32", ME_FLOAT32}, {"float64", ME_FLOAT64},
        {"complex64", ME_COMPLEX64}, {"complex128", ME_COMPLEX128}
    };
    lexer_skip_space(lex);
    const char *start = NULL;
    size_t length = 0;
    if (lexer_read_identifier(lex, &start, &length)) {
        for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
            if (strlen(types[i].name) == length && !strncmp(start, types[i].name, length)) {
                *dtype = types[i].dtype;
                return true;
            }
        }
    }
    dsl_set_error(error, lex->line, lex->column, "expected a canonical numeric dtype annotation");
    return false;
}

static bool parse_def(me_dsl_lexer *lex, me_dsl_program *program, me_dsl_error *error) {
    int line = lex->line;
    int column = lex->column;

    if (!lexer_match_keyword(lex, "def")) {
        dsl_set_error(error, line, column, "expected 'def'");
        return false;
    }

    lexer_skip_space(lex);
    const char *name_start = NULL;
    size_t name_len = 0;
    if (!lexer_read_identifier(lex, &name_start, &name_len)) {
        dsl_set_error(error, line, column, "expected function name");
        return false;
    }
    program->name = dsl_strndup(name_start, name_len);
    if (!program->name) {
        dsl_set_error(error, line, column, "out of memory");
        return false;
    }

    lexer_skip_space(lex);
    if (!consume_char(lex, '(')) {
        dsl_set_error(error, line, column, "expected '(' after function name");
        return false;
    }

    lexer_skip_space(lex);
    if (*lex->current != ')') {
        for (;;) {
            const char *param_start = NULL;
            size_t param_len = 0;
            if (!lexer_read_identifier(lex, &param_start, &param_len)) {
                dsl_set_error(error, line, column, "expected parameter name");
                return false;
            }
            if (!dsl_program_add_param(program, param_start, param_len, line, column, error)) {
                return false;
            }
            lexer_skip_space(lex);
            if (lex->allow_annotations && consume_char(lex, ':')) {
                if (!parse_dtype_annotation(lex, &program->param_dtypes[program->nparams - 1], error)) {
                    return false;
                }
                lexer_skip_space(lex);
            }
            if (*lex->current == ',') {
                lexer_advance(lex);
                lexer_skip_space(lex);
                continue;
            }
            if (*lex->current == ')') {
                break;
            }
            dsl_set_error(error, line, column, "expected ',' or ')' in parameter list");
            return false;
        }
    }
    if (!consume_char(lex, ')')) {
        dsl_set_error(error, line, column, "expected ')'");
        return false;
    }
    lexer_skip_space(lex);
    if (lex->allow_annotations && *lex->current == '-' && lex->current[1] == '>') {
        lexer_advance(lex);
        lexer_advance(lex);
        if (!parse_dtype_annotation(lex, &program->return_dtype, error)) return false;
        lexer_skip_space(lex);
    }
    if (!consume_char(lex, ':')) {
        dsl_set_error(error, line, column, "expected ':' after signature");
        return false;
    }

    lex->allow_docstring = true;
    if (!parse_if_body(lex, &program->block, line, column, false, error)) {
        return false;
    }

    return true;
}

static bool parse_program(me_dsl_lexer *lex, me_dsl_program *program, me_dsl_error *error) {
    memset(program, 0, sizeof(*program));
    program->fp_mode = ME_DSL_FP_STRICT;
    program->compiler = ME_DSL_COMPILER_LIBTCC;
    program->math = ME_DSL_MATH_AUTO;
    program->ulp = ME_DSL_ULP_OMIT;

    if (!dsl_parse_program_pragmas(lex ? lex->source : NULL,
                                   &program->fp_mode,
                                   &program->compiler,
                                   &program->math,
                                   &program->ulp,
                                   &program->fp_explicit,
                                   &program->compiler_explicit,
                                   &program->math_explicit,
                                   &program->ulp_explicit, error)) {
        return false;
    }

    lexer_skip_separators(lex);
    if (*lex->current == '\0') {
        dsl_set_error(error, lex->line, lex->column, "expected 'def'");
        return false;
    }

    if (!parse_def(lex, program, error)) {
        return false;
    }

    lexer_skip_separators(lex);
    if (*lex->current != '\0') {
        dsl_set_error(error, lex->line, lex->column, "unexpected content after function");
        return false;
    }

    return true;
}

me_dsl_program *me_dsl_parse(const char *source, me_dsl_error *error) {
    return me_dsl_parse_profile(source, ME_DSL_PROFILE_MENUDET_0_1, error);
}

static me_dsl_program *dsl_parse_impl(const char *source, me_dsl_semantic_profile profile,
                                     bool annotations, me_dsl_error *error) {
    if (error) {
        error->line = 0;
        error->column = 0;
        error->message[0] = '\0';
    }
    me_dsl_program *program = calloc(1, sizeof(*program));
    if (!program) {
        dsl_set_error(error, 0, 0, "out of memory");
        return NULL;
    }

    me_dsl_lexer lex;
    lexer_init(&lex, source);
    lex.semantic_profile = profile;
    lex.allow_annotations = annotations;
    if (!parse_program(&lex, program, error) || !dsl_lower_comparisons(program, source, error)) {
        me_dsl_program_free(program);
        return NULL;
    }

    return program;
}

me_dsl_program *me_dsl_parse_profile(const char *source, me_dsl_semantic_profile profile,
                                     me_dsl_error *error) {
    return dsl_parse_impl(source, profile, false, error);
}

me_dsl_program *me_dsl_parse_menudet02(const char *source, me_dsl_error *error) {
    return dsl_parse_impl(source, ME_DSL_PROFILE_MENUDET_0_1, true, error);
}

void me_dsl_program_free(me_dsl_program *program) {
    if (!program) {
        return;
    }
    free(program->name);
    for (int i = 0; i < program->nparams; i++) {
        free(program->params[i]);
    }
    free(program->params);
    dsl_block_free(&program->block);
    free(program);
}
