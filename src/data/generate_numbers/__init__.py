"""Random instance data per problem family."""

from src.data.generate_numbers import (
    assignment,
    bin_packing,
    facility_location,
    graph_coloring,
    job_shop,
    knapsack,
    production_planning,
    set_cover,
    transportation,
)

NUMBER_MODULES = {
    "assignment": assignment,
    "production_planning": production_planning,
    "knapsack": knapsack,
    "set_cover": set_cover,
    "job_shop": job_shop,
    "bin_packing": bin_packing,
    "graph_coloring": graph_coloring,
    "transportation": transportation,
    "facility_location": facility_location,
}
