#pragma once

#include "utils/Invariant.hpp"

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace ppforest2::utils {
  /** @brief One value of an enum and its name. */
  template<typename Enum> struct NameEntry {
    Enum value;
    char const* name;
  };

  /**
   * @brief The names of an enum's values, looked up in both directions.
   *
   * Strategies with an enum parameter write its name to JSON and read it
   * back through one table, so each name is written once. Build one with
   * `name_table`; `JsonReader::require_enum` validates against it.
   *
   * @code
   *   constexpr auto weight_names = utils::name_table<Weight>({
   *       {Weight::None, "none"},
   *       {Weight::Size, "size"},
   *   });
   *
   *   weight_names.name_of(Weight::Size);  // "size"
   *   weight_names.value_of("none");       // Weight::None
   * @endcode
   */
  template<typename Enum, std::size_t N> class NameTable {
  public:
    constexpr explicit NameTable(std::array<NameEntry<Enum>, N> const& entries)
        : entries(entries) {}

    /** @brief The name of @p value, which must be in the table. */
    char const* name_of(Enum value) const {
      for (auto const& entry : entries) {
        if (entry.value == value) {
          return entry.name;
        }
      }

      invariant(false, "NameTable: value missing from the table");
      return entries.front().name;
    }

    /** @brief The value named @p name, which must be in the table. */
    Enum value_of(std::string_view name) const {
      for (auto const& entry : entries) {
        if (name == entry.name) {
          return entry.value;
        }
      }

      invariant(false, "NameTable: name missing from the table");
      return entries.front().value;
    }

    /** @brief Whether some value is named @p name. */
    bool contains(std::string_view name) const {
      for (auto const& entry : entries) {
        if (name == entry.name) {
          return true;
        }
      }

      return false;
    }

    /** @brief Every name, in the order of the table. */
    std::vector<char const*> names() const {
      std::vector<char const*> result;
      result.reserve(N);

      for (auto const& entry : entries) {
        result.push_back(entry.name);
      }

      return result;
    }

    std::array<NameEntry<Enum>, N> entries;
  };

  /**
   * @brief Build a `NameTable` from a list of values and names.
   *
   * The table's size is deduced from the list, so only the enum is named.
   */
  template<typename Enum, std::size_t N> constexpr NameTable<Enum, N> name_table(NameEntry<Enum> const (&entries)[N]) {
    std::array<NameEntry<Enum>, N> copy{};

    for (std::size_t i = 0; i < N; ++i) {
      copy[i] = entries[i];
    }

    return NameTable<Enum, N>(copy);
  }
}
