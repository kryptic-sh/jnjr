//! Python 3 `repr(float)` via exact Dragon4 shortest digits with even-tie rounding.

use std::cmp::Ordering;
use std::fmt::Write;

/// Format `x` as Python's `repr(float)` writes it.
///
/// Uses the shortest decimal digits that round back to `x` with round-to-even
/// tie breaking, fixed notation for `-4 < point <= 16` (whole numbers get
/// `.0`), `d.ddde±XX` outside that range, and `nan` / `inf` / `-inf` for
/// non-finite values.
#[must_use]
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    let mut out = String::from(if x.is_sign_negative() { "-" } else { "" });
    if x == 0.0 {
        out.push_str("0.0");
        return out;
    }
    let (digits, point) = shortest_digits(x.abs());
    let n = digits.len() as i32;
    if point > -4 && point <= 16 {
        if point <= 0 {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', point.unsigned_abs() as usize));
            out.push_str(&digits);
        } else if point >= n {
            out.push_str(&digits);
            out.extend(std::iter::repeat_n('0', (point - n) as usize));
            out.push_str(".0");
        } else {
            let (int, frac) = digits.split_at(point as usize);
            write!(out, "{int}.{frac}").expect("writing to a String cannot fail");
        }
    } else {
        let (first, rest) = digits.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            write!(out, ".{rest}").expect("writing to a String cannot fail");
        }
        let exp = point - 1;
        let sign = if exp < 0 { '-' } else { '+' };
        write!(out, "e{sign}{:02}", exp.abs()).expect("writing to a String cannot fail");
    }
    out
}

/// Fixed-capacity stack big integer for exact Dragon4 IEEE-754 formatting (max ~1150 bits).
#[derive(Clone, Copy)]
struct BigUint {
    words: [u64; 24],
    len: usize,
}

impl BigUint {
    const fn zero() -> Self {
        Self {
            words: [0; 24],
            len: 0,
        }
    }

    const fn from_u64(v: u64) -> Self {
        let mut out = Self::zero();
        if v != 0 {
            out.words[0] = v;
            out.len = 1;
        }
        out
    }

    fn trim(&mut self) {
        while self.len > 0 && self.words[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        if self.len != other.len {
            return self.len.cmp(&other.len);
        }
        for i in (0..self.len).rev() {
            match self.words[i].cmp(&other.words[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        let max_len = self.len.max(other.len);
        let mut carry = 0_u128;
        for i in 0..max_len {
            let a = if i < self.len {
                u128::from(self.words[i])
            } else {
                0
            };
            let b = if i < other.len {
                u128::from(other.words[i])
            } else {
                0
            };
            let sum = a + b + carry;
            out.words[i] = sum as u64;
            carry = sum >> 64;
        }
        out.len = max_len;
        if carry != 0 {
            out.words[out.len] = carry as u64;
            out.len += 1;
        }
        out.trim();
        out
    }

    fn sub_assign(&mut self, other: &Self) {
        let mut borrow = 0_i128;
        for i in 0..self.len {
            let a = i128::from(self.words[i]);
            let b = if i < other.len {
                i128::from(other.words[i])
            } else {
                0
            };
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1_i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            self.words[i] = diff as u64;
        }
        self.trim();
    }

    fn shl_assign(&mut self, shift: u32) {
        if self.len == 0 || shift == 0 {
            return;
        }
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        if bit_shift == 0 {
            for i in (0..self.len).rev() {
                self.words[i + word_shift] = self.words[i];
            }
            for w in &mut self.words[..word_shift] {
                *w = 0;
            }
            self.len += word_shift;
        } else {
            let mut out = Self::zero();
            let mut carry = 0_u64;
            for i in 0..self.len {
                let w = self.words[i];
                out.words[i + word_shift] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            out.len = self.len + word_shift;
            if carry != 0 {
                out.words[out.len] = carry;
                out.len += 1;
            }
            *self = out;
        }
    }

    fn mul_u64_assign(&mut self, m: u64) {
        if self.len == 0 || m == 1 {
            return;
        }
        if m == 0 {
            self.len = 0;
            return;
        }
        let m = u128::from(m);
        let mut carry = 0_u128;
        for i in 0..self.len {
            let prod = u128::from(self.words[i]) * m + carry;
            self.words[i] = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            self.words[self.len] = carry as u64;
            self.len += 1;
        }
    }

    fn mul_pow10(&mut self, mut exp: u32) {
        const POW10_19: u64 = 10_000_000_000_000_000_000;
        while exp >= 19 {
            self.mul_u64_assign(POW10_19);
            exp -= 19;
        }
        if exp > 0 {
            self.mul_u64_assign(10_u64.pow(exp));
        }
    }

    fn div_rem_digit(&mut self, divisor: &Self) -> u8 {
        let mut q = 0_u8;
        while self.cmp(divisor) != Ordering::Less {
            self.sub_assign(divisor);
            q += 1;
        }
        q
    }
}

fn exceeds_upper_bound(r_plus_m: &BigUint, s: &BigUint, accept_bounds: bool) -> bool {
    match r_plus_m.cmp(s) {
        Ordering::Greater => true,
        Ordering::Equal => accept_bounds,
        Ordering::Less => false,
    }
}

/// Exact Burger-Dybvig Dragon4 shortest-digits decimal conversion with IEEE
/// round-half-to-even tie breaking for a finite positive `f64`.
fn shortest_digits(x: f64) -> (String, i32) {
    let bits = x.to_bits();
    let ieee_mantissa = bits & ((1_u64 << 52) - 1);
    let ieee_exp = ((bits >> 52) & 0x7ff) as i32;
    let (mant, exp) = if ieee_exp == 0 {
        (ieee_mantissa, -1074)
    } else {
        ((1_u64 << 52) | ieee_mantissa, ieee_exp - 1075)
    };
    let accept_bounds = (mant & 1) == 0;
    let asym = ieee_mantissa == 0 && ieee_exp > 1;

    let (mut r, mut s, mut m_plus, mut m_minus) = if exp >= 0 {
        let e = exp as u32;
        if asym {
            let mut r = BigUint::from_u64(mant << 2);
            r.shl_assign(e);
            let mut m_plus = BigUint::from_u64(2);
            m_plus.shl_assign(e);
            let mut m_minus = BigUint::from_u64(1);
            m_minus.shl_assign(e);
            (r, BigUint::from_u64(4), m_plus, m_minus)
        } else {
            let mut r = BigUint::from_u64(mant << 1);
            r.shl_assign(e);
            let mut m_plus = BigUint::from_u64(1);
            m_plus.shl_assign(e);
            (r, BigUint::from_u64(2), m_plus, m_plus)
        }
    } else {
        let e = (-exp) as u32;
        if asym {
            let mut s = BigUint::from_u64(1);
            s.shl_assign(e + 2);
            (
                BigUint::from_u64(mant << 2),
                s,
                BigUint::from_u64(2),
                BigUint::from_u64(1),
            )
        } else {
            let mut s = BigUint::from_u64(1);
            s.shl_assign(e + 1);
            (
                BigUint::from_u64(mant << 1),
                s,
                BigUint::from_u64(1),
                BigUint::from_u64(1),
            )
        }
    };

    let mut k = (x.log10().floor() as i32) + 1;
    if k > 0 {
        s.mul_pow10(k as u32);
    } else if k < 0 {
        let p = (-k) as u32;
        r.mul_pow10(p);
        m_plus.mul_pow10(p);
        m_minus.mul_pow10(p);
    }

    while exceeds_upper_bound(&r.add(&m_plus), &s, accept_bounds) {
        s.mul_u64_assign(10);
        k += 1;
    }
    loop {
        let mut scaled = r.add(&m_plus);
        scaled.mul_u64_assign(10);
        if exceeds_upper_bound(&scaled, &s, accept_bounds) {
            break;
        }
        r.mul_u64_assign(10);
        m_plus.mul_u64_assign(10);
        m_minus.mul_u64_assign(10);
        k -= 1;
    }

    let point = k;
    let mut digits = String::with_capacity(20);
    loop {
        r.mul_u64_assign(10);
        m_plus.mul_u64_assign(10);
        m_minus.mul_u64_assign(10);
        let q = r.div_rem_digit(&s);
        let low = match r.cmp(&m_minus) {
            Ordering::Less => true,
            Ordering::Equal => accept_bounds,
            Ordering::Greater => false,
        };
        let high = exceeds_upper_bound(&r.add(&m_plus), &s, accept_bounds);
        match (low, high) {
            (false, false) => digits.push((b'0' + q) as char),
            (true, false) => {
                digits.push((b'0' + q) as char);
                break;
            }
            (false, true) => {
                digits.push((b'0' + q + 1) as char);
                break;
            }
            (true, true) => {
                let two_r = r.add(&r);
                let chosen = match two_r.cmp(&s) {
                    Ordering::Less => q,
                    Ordering::Greater => q + 1,
                    Ordering::Equal => {
                        if q % 2 == 0 {
                            q
                        } else {
                            q + 1
                        }
                    }
                };
                digits.push((b'0' + chosen) as char);
                break;
            }
        }
    }

    (digits, point)
}
