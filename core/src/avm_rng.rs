use crate::backend::locale::LocaleBackend;

// https://github.com/adobe/avmplus/blob/858d034a3bd3a54d9b70909386435cf4aec81d21/core/MathUtils.cpp#L1546
const C1: i32 = 1376312589;
const C2: i32 = 789221;
const C3: i32 = 15731;
const K_RANDOM_PURE_MAX: i32 = 0x7FFFFFFF;

const U_XOR_MASK: u32 = 0x48000000;

// This struct should not be cloned or copied.
#[derive(Debug, Default)]
pub struct AvmRng {
    u_value: u32,
    crypto_state: u64,
}

impl AvmRng {
    /// Creates a deterministically seeded RNG from a 64-bit seed.
    /// Guarantees a non-zero initial LFSR state so it never falls back to wall-clock seeding.
    pub fn with_seed(seed: u64) -> Self {
        let mixed = splitmix64(seed);
        let lo = (mixed as u32) ^ ((mixed >> 32) as u32);
        let u_value = if lo == 0 { 1 } else { lo };
        Self {
            u_value,
            crypto_state: splitmix64(seed ^ 0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Returns the internal PRNG state words (used for deterministic state hashing/verification).
    #[inline]
    pub fn state_words(&self) -> (u32, u64) {
        (self.u_value, self.crypto_state)
    }

    /// Re-seeds the RNG deterministically.
    pub fn reseed(&mut self, seed: u64) {
        *self = Self::with_seed(seed);
    }

    /// Fills `dest` with deterministic pseudo-random bytes (used by `flash.crypto.generateRandomBytes`
    /// in deterministic mode).
    pub fn fill_bytes(&mut self, dest: &mut [u8]) {
        for chunk in dest.chunks_mut(8) {
            self.crypto_state = self.crypto_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let word = splitmix64(self.crypto_state);
            let bytes = word.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn init_with_seed(&mut self, seed: u32) {
        self.u_value = seed;
    }

    fn random_fast_next(&mut self) -> i32 {
        if (self.u_value & 1) != 0 {
            self.u_value = (self.u_value >> 1) ^ U_XOR_MASK;
        } else {
            self.u_value >>= 1;
        }
        self.u_value as i32
    }

    fn random_pure_hasher(&self, mut i_seed: i32) -> i32 {
        i_seed = ((i_seed << 13) ^ i_seed).wrapping_sub(i_seed >> 21);

        let mut i_result = i_seed.wrapping_mul(i_seed);
        i_result = i_result.wrapping_mul(C3);
        i_result = i_result.wrapping_add(C2);
        i_result = i_result.wrapping_mul(i_seed);
        i_result = i_result.wrapping_add(C1);
        i_result &= K_RANDOM_PURE_MAX;

        i_result = i_result.wrapping_add(i_seed);

        i_result = ((i_result << 13) ^ i_result).wrapping_sub(i_result >> 21);

        i_result
    }

    pub fn generate_random_number(&mut self, locale: &dyn LocaleBackend) -> i32 {
        // In avmplus, RNG is initialized on first use.
        if self.u_value == 0 {
            let seed = get_seed(locale);
            self.init_with_seed(seed);
        }

        let mut a_num = self.random_fast_next();

        a_num = self.random_pure_hasher(a_num.wrapping_mul(71));

        a_num & K_RANDOM_PURE_MAX
    }
}

// https://github.com/adobe-flash/avmplus/blob/65a05927767f3735db37823eebf7d743531f5d37/VMPI/PosixSpecificUtils.cpp#L18
fn get_seed(locale: &dyn LocaleBackend) -> u32 {
    locale.get_current_date_time().timestamp_micros() as u32
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
