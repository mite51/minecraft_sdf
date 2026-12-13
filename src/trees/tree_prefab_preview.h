#pragma once
#include "tree_prefab.h"
#include "../renderer.h"
#include <memory>
#include <string>

class TreePrefabPreview {
  public:
    TreePrefabPreview();
    bool open = false, isolate = true;
    void drawUI();
    void append(Renderer &renderer, Vec3 anchor, Vec3 right, Vec3 eye, Vec3 forward, std::vector<DrawItem> &items,
                std::vector<LineVertex> &lines);
    void release(Renderer &renderer);
    void openRecipe(const std::filesystem::path &path);
    bool setView(const std::string &name);
    bool setRotation(const std::string &degrees);
    void printStats() const;
    const std::string &lastError() const { return error; }

  private:
    enum View { Near, Far, Cells, Skeleton };
    struct Entry {
        TreePrefabs::Bake bake;
        std::filesystem::path recipeFile;
        Mesh *meshes[2]{};
        double prepareMs = 0, uploadMs = 0, reuseUs = 0;
        unsigned uploads = 0, reuses = 0;
    };
    std::shared_ptr<Entry> current, pinned;
    std::vector<std::shared_ptr<Entry>> resident;
    int species = TREE_OAK, age = AGE_ADULT, variation = 0, rotation = 0, view = Near;
    bool attempted = false;
    char recipePath[512]{};
    std::string error;
    void selectCatalog();
    void install(TreePrefabs::Bake bake);
    void drawEntry(Entry &entry, Renderer &renderer, Vec3 origin, std::vector<DrawItem> &items,
                   std::vector<LineVertex> &lines);
};
