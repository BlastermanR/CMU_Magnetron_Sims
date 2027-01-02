#ifndef RF_CONSTANTS_H
#define RF_CONSTANTS_H

// SI units. These three physical constants are exact definitions in SI.
namespace constants {
inline constexpr double pi = 3.141592653589793238462643383279502884;
inline constexpr double two_pi = 2.0 * pi;
inline constexpr double elementary_charge_c = 1.602176634e-19;
inline constexpr double boltzmann_constant_j_per_k = 1.380649e-23;
inline constexpr double speed_of_light_m_per_s = 299792458.0;
inline constexpr double vacuum_permittivity_f_per_m = 8.8541878188e-12;
inline constexpr double electron_mass_kg = 9.1093837139e-31;
inline constexpr double atomic_mass_unit_kg = 1.66053906660e-27;
inline constexpr double argon_atom_mass_kg = 39.948 * atomic_mass_unit_kg;
inline constexpr double argon_ion_mass_kg = argon_atom_mass_kg - electron_mass_kg;
}  // namespace constants

#endif
