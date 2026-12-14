const [{ account }, { contacts }] = await Promise.all([
  tools.find_account({ name: input.company }),
  tools.search_contacts({ name: input.name }),
]);
const matches = contacts.filter((c) => c.name === input.name && c.account_id === account.id);
if (matches.length === 0) return { result: "not_found", contact_id: "" };
if (matches.length > 1) return { result: "ambiguous", contact_id: "" };

await tools.update_contact({ contact_id: matches[0].id, field: input.field, value: input.value });
return { result: "updated", contact_id: matches[0].id };
